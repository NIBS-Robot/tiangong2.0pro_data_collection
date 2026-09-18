use crate::{
    action::{ActionMeta, ActionSync},
    config::RobotDaemonConfig,
    processors,
    utils::FpsTracker,
};
use anyhow::{Context, Result};
use dashmap::{DashMap, DashSet};
use dora_message::uhlc;
use dora_node_api::{
    arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray, StructArray},
    dora_core::config::DataId,
    ArrowData, DoraNode, Event, EventStream, Metadata, MetadataParameters, Parameter,
};
use futures::StreamExt;
use livekit_ext_rpc_rs::{
    error::{ErrorCode, ExtRpcError},
    ExtRpcInvocationData, ExtRpcService,
};
// use livekit::prelude::*;
use livekit::options::{TrackPublishOptions, VideoCodec, VideoEncoding};
use livekit::track::{LocalTrack, LocalVideoTrack, RemoteTrack, TrackSource};
use livekit::webrtc::{
    video_frame::{I420Buffer, VideoFormatType, VideoFrame, VideoRotation},
    video_source::{native::NativeVideoSource, RtcVideoSource, VideoResolution},
    video_stream::native::NativeVideoStream,
    video_track::RtcVideoTrack,
};
use livekit::{DataPacket, DataPacketKind, Room, RoomEvent, RoomOptions};
#[cfg(feature = "trace")]
use opentelemetry::global::{self, BoxedTracer};
#[cfg(feature = "metrics")]
use opentelemetry::metrics::Meter;
#[cfg(feature = "trace")]
use opentelemetry::trace::{self, TraceContextExt, Tracer};
#[cfg(any(feature = "trace", feature = "metrics"))]
use opentelemetry::{InstrumentationScope, KeyValue};
// use reqwest::Response;
#[cfg(feature = "metrics")]
use robot_learning_rust::otel::metrics::NetworkMetricsReporter;
use rxing::common::HybridBinarizer;
use rxing::{
    BarcodeFormat, DecodeHints, Luma8LuminanceSource, MultiFormatReader, MultiFormatWriter, Writer,
};
use serde::{Deserialize, Serialize};
use serde_json;
use std::time::{Duration, Instant};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{any::Any, sync::Arc};
use tokio::sync::{broadcast, mpsc::UnboundedReceiver};
use tokio::sync::{Mutex, RwLock};
use tracing::{debug, error, info, warn};
use uuid::Uuid;
use yuv::{
    rgb_to_yuv420, YuvChromaSubsampling, YuvConversionMode, YuvPlanarImageMut, YuvRange,
    YuvStandardMatrix,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Hash, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum DataType {
    Video,
    Data,
}
struct RequestedOutputs {
    output_map: DashMap<DataType, DashSet<String>>,
}

impl RequestedOutputs {
    pub fn new(node: &DoraNode) -> Result<Self> {
        let dataflow_descriptor = node.dataflow_descriptor();
        let node_id = node.id();

        let node_config = dataflow_descriptor
            .nodes
            .iter()
            .find(|n| n.id.to_string() == node_id.to_string())
            .context(format!("Node with id {node_id} not found in dataflow"))?;

        let node_outputs: DashSet<String> = DashSet::from_iter(
            node_config
                .custom
                .clone()
                .unwrap()
                .run_config
                .outputs
                .iter()
                .map(|o| o.to_string()),
        );

        let output_map = DashMap::new();
        for node_output in node_outputs.iter() {
            let parts: Vec<&str> = node_output.split(".").collect();
            if parts.len() < 2 {
                continue;
            }

            let data_type_str = parts[1];
            let remaining = node_output.trim_start_matches(&format!("{data_type_str}."));

            // Use serde to deserialize the data type
            let data_type: Result<DataType, _> =
                serde_json::from_str(&format!("\"{data_type_str}\""));
            if let Ok(data_type) = data_type {
                output_map
                    .entry(data_type)
                    .or_insert(DashSet::new())
                    .insert(remaining.to_string());
            } else {
                warn!("Ignoring invalid output format: {}", data_type_str);
            }
        }
        Ok(Self { output_map })
    }

    pub fn has_output(&self, data_type: DataType, name: &str) -> bool {
        self.output_map
            .get(&data_type)
            .is_some_and(|set| set.contains(name))
    }
}

pub struct RobotDaemon {
    config: RobotDaemonConfig,
    shutdown_tx: broadcast::Sender<()>,
    // dora
    dora_node: Arc<Mutex<DoraNode>>,

    // Action Sync
    action_sync: ActionSync<ArrowData>,

    // Extended RPC service
    rpc_service: ExtRpcService,

    // livekit
    livekit_room: Option<Arc<Room>>,

    // Publisher components
    video_sources: Arc<DashMap<String, NativeVideoSource>>,
    publisher_attributes: Arc<DashMap<String, String>>,

    // Subscriber components
    requested_outputs: Arc<RequestedOutputs>,
    #[allow(dead_code)]
    processed_data: Arc<DashSet<String>>,
    current_owner: Arc<Mutex<Option<String>>>,
    last_activity: Arc<Mutex<Option<Instant>>>,
    lease_timeout: Duration,
    media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,

    // Shared components
    fps_trackers: Arc<DashMap<String, FpsTracker>>,

    // Observability
    #[cfg(feature = "trace")]
    #[allow(dead_code)]
    tracer: BoxedTracer,
    #[cfg(feature = "metrics")]
    meter: Meter,
    #[cfg(feature = "metrics")]
    meter_elements: Arc<DashMap<String, Box<dyn Any + Send + Sync>>>,
    #[cfg(feature = "metrics")]
    network_metrics_reporter: Option<NetworkMetricsReporter>,
}

impl RobotDaemon {
    pub fn new(config: RobotDaemonConfig, dora_node: DoraNode) -> Result<Self> {
        let (shutdown_tx, _) = broadcast::channel(1);

        // Use the provided dora_node

        #[cfg(any(feature = "trace", feature = "metrics"))]
        let scope = InstrumentationScope::builder("robot-daemon")
            .with_attributes(vec![KeyValue::new("service.name", "robot-daemon")])
            .build();

        let requested_outputs =
            Arc::new(RequestedOutputs::new(&dora_node).context("Could not get requested outputs")?);

        Ok(Self {
            config,
            shutdown_tx,
            dora_node: Arc::new(Mutex::new(dora_node)),
            action_sync: ActionSync::new(),
            rpc_service: ExtRpcService::new(),
            livekit_room: None,
            video_sources: Arc::new(DashMap::new()),
            publisher_attributes: Arc::new(DashMap::new()),
            requested_outputs,
            processed_data: Arc::new(DashSet::new()),
            current_owner: Arc::new(Mutex::new(None)),
            last_activity: Arc::new(Mutex::new(None)),
            lease_timeout: Duration::from_secs(3600),
            media_server_time: Arc::new(RwLock::new(None)),
            fps_trackers: Arc::new(DashMap::new()),
            #[cfg(feature = "trace")]
            tracer: global::tracer_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter: global::meter_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter_elements: Arc::new(DashMap::new()),
            #[cfg(feature = "metrics")]
            network_metrics_reporter: None,
        })
    }

    /// Initialize components
    async fn init_components(&mut self) -> Result<()> {
        info!("Initializing robot daemon components");

        #[cfg(feature = "metrics")]
        self.init_meter_elements();

        // livekit

        Ok(())
    }

    #[cfg(feature = "metrics")]
    fn init_meter_elements(&mut self) {
        // Publisher metrics
        self.meter_elements.insert(
            "video_frames_published".to_string(),
            Box::new(
                self.meter
                    .u64_counter("video_frames_published")
                    .with_description("Number of video frames published by the bridge")
                    .build(),
            ),
        );

        self.meter_elements.insert(
            "data_packets_published".to_string(),
            Box::new(
                self.meter
                    .u64_counter("data_packets_published")
                    .with_description("Number of data packets published by the bridge")
                    .build(),
            ),
        );

        // Subscriber metrics
        self.meter_elements.insert(
            "video_frames_received".to_string(),
            Box::new(
                self.meter
                    .u64_counter("video_frames_received")
                    .with_description("Number of video frames received by the bridge")
                    .build(),
            ),
        );

        self.meter_elements.insert(
            "data_packets_received".to_string(),
            Box::new(
                self.meter
                    .u64_counter("data_packets_received")
                    .with_description("Number of data packets received by the bridge")
                    .build(),
            ),
        );

        // Common metrics
        self.meter_elements.insert(
            "events_handled".to_string(),
            Box::new(
                self.meter
                    .u64_counter("events_handled")
                    .with_description("Number of events handled by the bridge")
                    .build(),
            ),
        );

        // Start network metrics reporter
        self.network_metrics_reporter = Some(NetworkMetricsReporter::new(
            self.meter.clone(),
            Duration::from_secs(5),
        ));
    }

    /// Helper function to work with meter elements
    #[cfg(feature = "metrics")]
    #[allow(dead_code)]
    fn with_meter_element<T: Any>(&self, name: &str, f: impl FnOnce(&T)) {
        if let Some(ref_val) = self.meter_elements.get(name) {
            if let Some(element) = ref_val.downcast_ref::<T>() {
                f(element);
            }
        }
    }

    /// Connect to the LiveKit room
    pub async fn connect(&mut self) -> Result<UnboundedReceiver<RoomEvent>> {
        let token = self.config.auth_config.get_livekit_token().await?;

        let (room, room_events) =
            Room::connect(&self.config.livekit_url, &token, RoomOptions::default()).await?;

        info!("Successfully connected to room: {:?}", room.name());

        let room_arc = Arc::new(room);

        // Register RPC methods for control management before storing the room
        Self::register_rpc_methods(&room_arc, &self.current_owner, &self.last_activity);

        // Setup ExtRpcService with the room
        self.rpc_service.setup_room(room_arc.clone());

        // Register skill methods as RPC handlers
        self.register_skill_rpc_handlers().await?;

        self.livekit_room = Some(room_arc);

        Ok(room_events)
    }

    /// Register RPC methods for control management (subscriber functionality)
    fn register_rpc_methods(
        room: &Room,
        current_owner: &Arc<Mutex<Option<String>>>,
        last_activity: &Arc<Mutex<Option<Instant>>>,
    ) {
        info!("Attempting to register RPC methods...");

        // Clone the necessary data for the closures
        let current_owner_request = current_owner.clone();
        let last_activity_request = last_activity.clone();

        room.local_participant()
            .register_rpc_method("request_control".to_string(), move |data| {
                let current_owner = current_owner_request.clone();
                let last_activity = last_activity_request.clone();

                Box::pin(async move {
                    info!(
                        "RPC method 'request_control' called by: {}",
                        data.caller_identity
                    );
                    let mut owner_guard = current_owner.lock().await;
                    let mut activity_guard = last_activity.lock().await;

                    if owner_guard.is_none() {
                        *owner_guard = Some(data.caller_identity.to_string());
                        *activity_guard = Some(Instant::now());
                        info!("Control granted to: {}", data.caller_identity);
                        Ok("OK".to_string())
                    } else if owner_guard.as_ref().unwrap() == &data.caller_identity.to_string() {
                        *activity_guard = Some(Instant::now());
                        info!("Control renewed for: {}", data.caller_identity);
                        Ok("OK".to_string())
                    } else {
                        info!(
                            "Control request rejected for: {} (busy)",
                            data.caller_identity
                        );
                        return Ok(format!(
                            "BUSY. Current owner: {}",
                            owner_guard.as_ref().unwrap()
                        ));
                    }
                })
            });

        let current_owner_release = current_owner.clone();
        let last_activity_release = last_activity.clone();

        room.local_participant()
            .register_rpc_method("release_control".to_string(), move |data| {
                let current_owner = current_owner_release.clone();
                let last_activity = last_activity_release.clone();

                Box::pin(async move {
                    info!(
                        "RPC method 'release_control' called by: {}",
                        data.caller_identity
                    );
                    let mut owner_guard = current_owner.lock().await;
                    let mut activity_guard = last_activity.lock().await;

                    if owner_guard.is_some()
                        && owner_guard.as_ref().unwrap() == &data.caller_identity.to_string()
                    {
                        *owner_guard = None;
                        *activity_guard = None;
                        info!("Control released by: {}", data.caller_identity);
                        Ok("OK".to_string())
                    } else {
                        info!(
                            "Control release rejected for: {} (not owner)",
                            data.caller_identity
                        );
                        Ok("NOT_OWNER".to_string())
                    }
                })
            });

        info!("RPC methods 'request_control' and 'release_control' registered successfully");
    }

    /// Register skill RPC handlers based on known_nodes in action router
    async fn register_skill_rpc_handlers(&mut self) -> Result<()> {
        info!("Registering skill RPC handlers");

        // Iterate through known_nodes in action router
        for (action_id, rpc_name) in &self.config.action_request {
            let action_sync_clone = self.action_sync.clone();
            let dora_node_clone = self.dora_node.clone();
            let action_id_clone = action_id.clone();
            let rpc_name_clone = rpc_name.clone();

            self.rpc_service.register_method(
                rpc_name_clone.clone(),
                move |data: ExtRpcInvocationData| {
                    let rpc_name = rpc_name_clone.clone();
                    let action_id = action_id_clone.clone();

                    let action_sync = action_sync_clone.clone();
                    let dora_node = dora_node_clone.clone();

                    Box::pin(async move {
                        info!(
                            "RPC method '{}' called by: {}",
                            rpc_name, data.caller_identity
                        );

                        Self::handle_skill_rpc_call(
                            action_id,
                            data.payload,
                            action_sync,
                            dora_node,
                            data.timeout_ms,
                        )
                        .await
                        .map_err(|e| {
                            error!("Skill RPC call failed: {}", e);
                            ExtRpcError::_built_in(ErrorCode::MethodException, Some(e.to_string()))
                        })
                    })
                },
                false,
            );

            info!(
                "Registered RPC method {} for action id: {}",
                rpc_name, action_id
            );
        }

        self.rpc_service
            .set_local_methods()
            .await
            .map_err(|e| anyhow::anyhow!("RPC set local method failed: {}", e.message))?;
        Ok(())
    }

    /// Handle skill RPC call through action router
    async fn handle_skill_rpc_call(
        action_id: String,
        payload: Vec<u8>,
        action_sync: ActionSync<ArrowData>,
        dora_node: Arc<Mutex<DoraNode>>,
        timeout: u32,
    ) -> Result<Vec<u8>> {
        // Generate UUID for this action request
        let uuid = Uuid::new_v4();

        // Get receiver for response
        let receiver = action_sync.create_request(uuid);

        // Convert string payload
        let payload = String::from_utf8(payload).expect("Invalid UTF-8 payload");

        // Get arrow data from payload
        let arrow_data: Arc<dyn Array> = Arc::new(StringArray::from(vec![payload]));

        // Create action metadata
        let action_meta = ActionMeta { uuid, action_id };

        // Send action request directly through dora node
        let mut node_guard = dora_node.lock().await;
        node_guard
            .send_output(
                DataId::from("_request_out".to_string()),
                action_meta.to_parameters(),
                arrow_data,
            )
            .map_err(|e| anyhow::anyhow!("Failed to send RPC action request: {}", e))?;
        drop(node_guard);

        // Wait for response with timeout using ActionSync
        match action_sync
            .wait_for_response(receiver, uuid, Duration::from_millis(timeout as u64))
            .await
        {
            Ok(response_payload) => {
                // Convert Arrow data back to Vec<u8>
                Ok(response_payload
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        anyhow::anyhow!("Expected RPC action response to be a StringArray")
                    })?
                    .value(0)
                    .to_string()
                    .into_bytes())
            }
            Err(e) => Err(e),
        }
    }

    /// Check control lease expiration (subscriber functionality)
    async fn check_control_lease(&self) {
        let mut current_owner = self.current_owner.lock().await;
        let mut last_activity = self.last_activity.lock().await;

        if let (Some(_owner), Some(last)) = (current_owner.as_ref(), last_activity.as_ref()) {
            let elapsed = last.elapsed();
            info!(
                "Lease checker: owner={:?}, last_activity={:?}, elapsed={:?}",
                current_owner, last_activity, elapsed
            );
            if elapsed > self.lease_timeout {
                *current_owner = None;
                *last_activity = None;
                info!("Lease expired, released control");
            }
        }
    }

    async fn handle_room_event(self: Arc<Self>, event: RoomEvent) {
        match event {
            RoomEvent::Disconnected { reason } => {
                warn!("Room disconnected: {:?}", reason);
            }
            RoomEvent::TrackSubscribed {
                track,
                publication: _,
                participant: _,
            } => match track {
                RemoteTrack::Video(video_track) => {
                    debug!("Video track discovered: {:?}", video_track);
                    if !self
                        .requested_outputs
                        .has_output(DataType::Video, &video_track.name())
                    {
                        return;
                    }
                    let self_arc = Arc::clone(&self);
                    let rtc_track = video_track.rtc_track();
                    let dora_node = self.dora_node.clone();
                    let fps_trackers = self.fps_trackers.clone();
                    let media_server_time = self.media_server_time.clone();

                    tokio::spawn(async move {
                        if let Err(e) = self_arc
                            .process_video_stream(
                                video_track.name(),
                                rtc_track,
                                dora_node,
                                fps_trackers,
                                media_server_time,
                            )
                            .await
                        {
                            error!("Error processing video stream: {}", e);
                        }
                    });
                }
                RemoteTrack::Audio(audio_track) => {
                    debug!("Audio track discovered: {:?}", audio_track);
                }
            },
            // TODO: do we need bytestream?
            RoomEvent::DataReceived {
                payload,
                topic,
                kind,
                participant,
            } => {
                debug!("Received data from participant: {:?}", participant);
                let topic = topic.unwrap_or("None".to_string());
                // TODO: remove this once teleop data is properly handled
                if !self.requested_outputs.has_output(DataType::Data, &topic)
                    && !topic.starts_with("teleop")
                {
                    return;
                }

                debug!(
                    "Received {} data for topic: {}",
                    match kind {
                        DataPacketKind::Reliable => "reliable",
                        DataPacketKind::Lossy => "lossy",
                    },
                    topic
                );

                if kind == DataPacketKind::Lossy && payload.len() > 1300 {
                    warn!("Payload is exceeding the recommended size of 1300 bytes for lossy data: {}", payload.len());
                }

                if let Err(e) = self.process_received_data(&topic, &payload).await {
                    error!("Error processing data for topic {}: {}", topic, e);
                }
            }
            _ => {}
        }
    }

    /// Handle Dora events for publishing data
    pub async fn handle_dora_event(self: Arc<Self>, event: Event) -> Result<()> {
        // info!("Received dora event: {:?}", event);

        #[cfg(feature = "trace")]
        {
            // TODO: Add proper tracing without Send issues
            debug!("Handling dora event with tracing");
        }

        match event {
            Event::Input { id, metadata, data } => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attributes(vec![
                        KeyValue::new("event.id", id.to_string()),
                        KeyValue::new("event.type", "input"),
                    ]);
                });
                self.handle_dora_input_event(id, metadata, data).await?;
            }
            Event::InputClosed { id } => {
                info!("Input {} closed", id);
                // Successfully handled input event
            }
            Event::Stop => {
                info!("Received stop signal");
                self.shutdown_tx
                    .send(())
                    .context("Failed to send shutdown signal")?;
            }
            _ => {
                // Handle other event types
            }
        }
        Ok(())
    }

    /// Handle input events (publisher functionality)
    async fn handle_dora_input_event(
        self: Arc<Self>,
        id: DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        #[cfg(feature = "metrics")]
        {
            // TODO: Implement metrics collection for events
            debug!("Event handled: {}", id);
        }

        match id.as_str() {
            "stop" => {
                info!("Received stop signal");
                self.shutdown_tx
                    .send(())
                    .context("Failed to send shutdown signal")?;
                Ok(())
            }
            "publisher_attributes" => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "attributes"));
                });
                self.process_publisher_attributes(data).await.map_err(|e| {
                    error!("Failed to process attributes for topic {}: {}", id, e);
                    e
                })?;
                Ok(())
            }
            // "tick" => {
            //     debug!("Publishing timestamp: {}", metadata.timestamp());
            //     self.publish_timestamp_qrcode(metadata).await?;
            //     Ok(())
            // }
            _ if id.starts_with("image/") => {
                debug!("Processing image for topic: {}", id);
                self.publish_dora_image(&id, metadata, data).await?;
                Ok(())
            }
            _ if id.starts_with("data/") => {
                debug!("Processing data for topic: {}", id);
                self.publish_dora_data(&id, metadata, data).await?;
                Ok(())
            }
            _ if id.starts_with("status/") => {
                debug!("Processing status for topic: {}", id);
                self.publish_robot_status(&id, metadata, data).await?;
                Ok(())
            }
            _ if id.starts_with("file/") => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "file"));
                });
                // File processing not implemented yet
                Ok(())
            }
            _ if id.starts_with("_request_in/") => {
                debug!("Processing action request for topic: {}", id);
                self.handle_action_request(&id, metadata, data).await?;
                Ok(())
            }
            _ if id.starts_with("_response_in/") => {
                debug!("Processing action response for topic: {}", id);
                self.handle_action_response(&id, metadata, data).await?;
                Ok(())
            }
            _ => {
                // Handle other topic types
                Ok(())
            }
        }
    }

    /// Process received data
    async fn process_received_data(self: Arc<Self>, topic: &str, payload: &[u8]) -> Result<()> {
        let (data, timestamp) = if topic.starts_with("teleop") {
            let string_data = String::from_utf8_lossy(payload).to_string();
            (
                Arc::new(StringArray::from(vec![string_data])) as ArrayRef,
                None,
            )
        } else {
            processors::data::deserialize_dora_data(payload)
                .context("Failed to deserialize dora data")?
        };

        let mut parameters = MetadataParameters::default();
        if let Some(timestamp) = timestamp {
            parameters.insert(
                "timestamp_us".to_string(),
                Parameter::String(timestamp.to_duration().as_micros().to_string()),
            );
        }

        let mut node_guard = self.dora_node.lock().await;
        debug!("Sending data to topic {}: {:?}", topic, &data);
        node_guard
            .send_output(DataId::from(format!("data/{topic}")), parameters, data)
            .map_err(|e| anyhow::anyhow!("Failed to send output: {}", e))?;

        Ok(())
    }

    /// Process publisher attributes from dora input
    async fn process_publisher_attributes(&self, data: ArrowData) -> Result<()> {
        use anyhow::anyhow;

        // Try to downcast to StructArray
        let struct_array = data
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| anyhow!("Expected ArrowData to be a StructArray for attributes"))?;

        for (i, field) in struct_array.fields().iter().enumerate() {
            let name = field.name();
            let raw_data: &ArrayRef = struct_array.column(i);
            if raw_data.len() > 1 || raw_data.is_empty() {
                return Err(anyhow!(
                    "Expected ArrowData to be a single string for attributes, current length: {}",
                    raw_data.len()
                ));
            }
            let value: String = match raw_data.data_type() {
                dora_message::arrow_schema::DataType::Utf8
                | dora_message::arrow_schema::DataType::LargeUtf8 => raw_data
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be a StringArray for attributes")
                    })?
                    .value(0)
                    .to_string(),
                dora_message::arrow_schema::DataType::Int8
                | dora_message::arrow_schema::DataType::Int16
                | dora_message::arrow_schema::DataType::Int32
                | dora_message::arrow_schema::DataType::Int64 => raw_data
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be an Int64Array for attributes")
                    })?
                    .value(0)
                    .to_string(),
                dora_message::arrow_schema::DataType::Float16
                | dora_message::arrow_schema::DataType::Float32
                | dora_message::arrow_schema::DataType::Float64 => raw_data
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be a Float64Array for attributes")
                    })?
                    .value(0)
                    .to_string(),
                _ => {
                    return Err(anyhow!(
                        "Expected ArrowData to be a StringArray or Int64Array for attributes"
                    ));
                }
            };
            let old_value = self.publisher_attributes.insert(name.to_string(), value);
            if old_value.is_some() {
                info!(
                    "Overwriting existing attribute: {} = {}",
                    name,
                    old_value.unwrap()
                );
            }
        }

        info!("Setting attributes: {:?}", self.publisher_attributes);
        let room = self.get_room()?;
        let new_attributes = self
            .publisher_attributes
            .iter()
            .map(|r| (r.key().clone(), r.value().clone()))
            .collect();
        room.local_participant()
            .set_attributes(new_attributes)
            .await
            .context("Failed to set publisher attributes")?;
        Ok(())
    }

    /// Process dora image data
    async fn publish_dora_image(
        &self,
        id: &DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        #[cfg(feature = "metrics")]
        {
            // TODO: Implement proper metrics collection
            debug!("Video frame published for topic: {}", id);
        }

        #[cfg(feature = "trace")]
        {
            // TODO: Add proper tracing without Send issues
            debug!("Processing dora image with tracing: {}", id);
        }

        let (rgb_data, width, height) = {
            #[cfg(feature = "trace")]
            debug!("Decoding dora image for topic: {}", id);

            processors::image::decode_dora_image(&metadata, data)
                .context("Failed to decode dora image")?
        };

        self.publish_video_frame(id, metadata.timestamp(), &rgb_data, width, height)
            .await
            .context("Failed to publish video frame")?;

        #[cfg(feature = "trace")]
        debug!(
            "Published video frame for topic: {} ({}x{})",
            id, width, height
        );

        Ok(())
    }

    async fn publish_video_frame(
        &self,
        topic: &str,
        timestamp: uhlc::Timestamp,
        image_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        #[cfg(feature = "trace")]
        debug!("Publishing video frame for topic: {}", topic);

        // Initialize video source if needed
        self.try_init_video_source(topic, width, height).await?;

        let video_frame = self
            .prepare_video_frame(image_data, timestamp, width, height)
            .await
            .context("Failed to prepare video frame")?;

        let source = self
            .video_sources
            .get(topic)
            .context("Video source not found")?;

        // Capture the frame
        source.capture_frame(&video_frame);

        // Update FPS tracking
        if let Some(mut tracker) = self.fps_trackers.get_mut(topic) {
            tracker.update(topic, "Publishing");
        }

        Ok(())
    }

    /// Prepare a video frame from image data (publisher functionality)
    async fn prepare_video_frame(
        &self,
        image_data: &[u8],
        timestamp: uhlc::Timestamp,
        width: u32,
        height: u32,
    ) -> Result<VideoFrame<I420Buffer>> {
        #[cfg(feature = "trace")]
        debug!("Preparing video frame: {}x{}", width, height);

        // Convert RGB to YUV420
        let mut planar_image =
            YuvPlanarImageMut::<u8>::alloc(width, height, YuvChromaSubsampling::Yuv420);
        rgb_to_yuv420(
            &mut planar_image,
            image_data,
            width * 3_u32,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        )
        .context("Failed to convert RGB to YUV420")?;

        let y_plane_data = planar_image.y_plane.borrow().to_vec();
        let u_plane_data = planar_image.u_plane.borrow().to_vec();
        let v_plane_data = planar_image.v_plane.borrow().to_vec();

        let mut buffer = I420Buffer::new(width, height);
        let (y_plane, u_plane, v_plane) = buffer.data_mut();
        y_plane.copy_from_slice(&y_plane_data);
        u_plane.copy_from_slice(&u_plane_data);
        v_plane.copy_from_slice(&v_plane_data);

        Ok(VideoFrame {
            rotation: VideoRotation::VideoRotation0,
            timestamp_us: timestamp.get_time().to_duration().as_micros() as i64,
            buffer,
        })
    }

    /// Publish timestamp as QR code (publisher functionality)
    #[allow(dead_code)]
    async fn publish_timestamp_qrcode(&self, metadata: Metadata) -> Result<()> {
        #[cfg(feature = "trace")]
        debug!("Publishing timestamp QR code");

        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros()
            .to_string();

        let writer = MultiFormatWriter;
        let size = 20;
        let format = BarcodeFormat::QR_CODE;
        let matrix = writer
            .encode(&current_time, &format, size, size)
            .context("Failed to encode QR code")?;

        let qr_width = matrix.width();
        let qr_height = matrix.height();
        let mut image_data = vec![0; (qr_width * qr_height * 3) as usize];

        // Fill with white background
        for i in 0..(qr_width * qr_height) {
            image_data[i as usize * 3] = 255; // R
            image_data[i as usize * 3 + 1] = 255; // G
            image_data[i as usize * 3 + 2] = 255; // B
        }

        // Draw QR code
        for i in 0..qr_height {
            for j in 0..qr_width {
                if matrix.get(j, i) {
                    image_data[(i * qr_width + j) as usize * 3] = 0; // R
                    image_data[(i * qr_width + j) as usize * 3 + 1] = 0; // G
                    image_data[(i * qr_width + j) as usize * 3 + 2] = 0; // B
                }
            }
        }

        self.publish_video_frame(
            "timestamp_us",
            metadata.timestamp(),
            &image_data,
            qr_width,
            qr_height,
        )
        .await
        .context("Failed to publish video frame")?;

        Ok(())
    }

    /// Get a reference to the connected room
    fn get_room(&self) -> Result<&Arc<Room>> {
        self.livekit_room.as_ref().context("Room not connected")
    }

    /// Initialize a video source for a specific topic (publisher functionality)
    async fn try_init_video_source(&self, topic: &str, width: u32, height: u32) -> Result<()> {
        let room = self.get_room()?;

        if self.video_sources.contains_key(topic) {
            return Ok(()); // Already initialized
        }

        #[cfg(feature = "trace")]
        debug!(
            "Initializing video source: {} ({}x{})",
            topic, width, height
        );

        info!(
            "Initializing video source for topic: {} ({}x{})",
            topic, width, height
        );

        let source = NativeVideoSource::new(VideoResolution { width, height });
        let track =
            LocalVideoTrack::create_video_track(topic, RtcVideoSource::Native(source.clone()));

        let options = TrackPublishOptions {
            source: TrackSource::Camera,
            simulcast: false,
            video_codec: VideoCodec::VP9,
            video_encoding: Some(VideoEncoding {
                max_bitrate: 3_000_000,
                max_framerate: 60.0,
            }),
            // stream: self.config.identity.clone().unwrap_or_default(),
            ..Default::default()
        };

        let publication = room
            .local_participant()
            .publish_track(LocalTrack::Video(track), options)
            .await
            .context("Failed to publish video track")?;

        self.video_sources.insert(topic.to_string(), source);

        info!(
            "Successfully published track: {} with SID: {}",
            publication.name(),
            publication.sid()
        );

        // Initialize FPS tracker
        self.fps_trackers
            .insert(topic.to_string(), FpsTracker::new());

        Ok(())
    }

    /// Process dora data
    async fn publish_dora_data(
        &self,
        id: &DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        #[cfg(feature = "metrics")]
        {
            // TODO: Implement proper metrics collection
            debug!("Data packet published for topic: {}", id);
        }

        #[cfg(feature = "trace")]
        debug!(
            "Processing dora data: topic={}, type={}, length={}, timestamp={}",
            id,
            data.data_type(),
            data.len(),
            metadata.timestamp()
        );

        let payload = {
            #[cfg(feature = "trace")]
            debug!("Serializing dora data for topic: {}", id);

            processors::data::serialize_dora_data(data, &metadata.timestamp())
                .context("Failed to serialize dora data")?
        };

        let room = self.get_room()?;

        debug!("Sending data to topic {}: {} bytes", id, payload.len());

        if payload.len() > 10240 {
            warn!(
                "Data payload for topic {} exceeds 10KB limit: {} bytes, skip processing",
                id,
                payload.len()
            );
            return Ok(());
        }

        let reliable = payload.len() > 1024;
        room.local_participant()
            .publish_data(DataPacket {
                payload,
                topic: Some(id.to_string()),
                destination_identities: vec![],
                reliable,
            })
            .await
            .context("Failed to publish data")?;

        Ok(())
    }

    /// Process a video stream (subscriber functionality)
    async fn process_video_stream(
        self: Arc<Self>,
        topic: String,
        rtc_track: RtcVideoTrack,
        node: Arc<Mutex<DoraNode>>,
        fps_trackers: Arc<DashMap<String, FpsTracker>>,
        media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,
    ) -> Result<()> {
        info!("Processing video stream for topic: {}", topic);
        fps_trackers.insert(topic.clone(), FpsTracker::new());

        let mut video_stream = NativeVideoStream::new(rtc_track);
        let data_id = DataId::from(topic.to_string());

        #[cfg(feature = "trace")]
        let tracer = global::tracer("livekit-dora-bridge-unified");

        while let Some(video_frame) = video_stream.next().await {
            #[cfg(feature = "trace")]
            let span = tracer
                .span_builder("process_video_stream")
                .with_attributes(vec![
                    KeyValue::new("video.topic", topic.to_string()),
                    KeyValue::new("video.timestamp_us.recv", video_frame.timestamp_us),
                    KeyValue::new("video.width", video_frame.buffer.width() as i64),
                    KeyValue::new("video.height", video_frame.buffer.height() as i64),
                ])
                .start(&tracer);
            #[cfg(feature = "trace")]
            let cx = opentelemetry::Context::current().with_span(span);

            debug!("received video frame from topic: {topic} - {video_frame:#?}");

            let width = video_frame.buffer.width();
            let height = video_frame.buffer.height();
            let mut data = vec![0u8; (width * height * 4) as usize];
            video_frame.buffer.to_argb(
                VideoFormatType::ABGR,
                &mut data,
                width * 4_u32,
                width as i32,
                height as i32,
            );

            if topic == "timestamp_us" {
                let data = data
                    .chunks_exact(4)
                    .map(|chunk| chunk[1])
                    .collect::<Vec<u8>>();
                let img =
                    image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(width, height, data)
                        .unwrap();

                let luma_source =
                    Luma8LuminanceSource::new(img.to_vec(), img.width(), img.height());
                let mut bitmap = rxing::BinaryBitmap::new(HybridBinarizer::new(luma_source));
                let mut reader = MultiFormatReader::default();
                let hints = DecodeHints {
                    TryHarder: Some(true),
                    ..Default::default()
                };
                reader.set_hints(&hints);
                let result = reader.decode_with_state(&mut bitmap);
                if let Ok(result) = result {
                    let timestamp_us = result.getText().parse::<u128>().unwrap();
                    media_server_time
                        .write()
                        .await
                        .replace((timestamp_us, Instant::now()));
                } else {
                    warn!("Failed to decode timestamp");
                }
            } else {
                let (data, mut meta_params) = {
                    #[cfg(feature = "trace")]
                    debug!("Encoding dora image for topic: {}", topic);

                    processors::image::encode_dora_image_rgb_from_rgba(
                        &data,
                        width as usize,
                        height as usize,
                        None,
                    )
                    .context("Failed to encode video frame to dora image")?
                };

                if let Some((server_time_us, client_time)) = *media_server_time.read().await {
                    let timestamp_us =
                        Instant::now().duration_since(client_time).as_micros() + server_time_us;
                    meta_params.insert(
                        "timestamp_us".to_string(),
                        Parameter::String(timestamp_us.to_string()),
                    );
                }

                let mut node_guard = node.lock().await;
                node_guard
                    .send_output(data_id.clone(), meta_params, data)
                    .map_err(|e| anyhow::anyhow!("Failed to send output: {}", e))?;

                if let Some(mut tracker) = fps_trackers.get_mut(&topic) {
                    tracker.update(&topic, "Receiving");
                }
            }

            #[cfg(feature = "trace")]
            cx.span().end();
        }

        Ok(())
    }

    /// Publish robot status data
    async fn publish_robot_status(&self, id: &DataId, _: Metadata, data: ArrowData) -> Result<()> {
        debug!("Publishing robot status for topic: {}", id);

        // Convert ArrowData to StringArray
        let string_array = data.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
            anyhow::anyhow!("Expected ArrowData to be a StringArray for robot status")
        })?;

        if string_array.is_empty() {
            warn!("Empty Robot status received");
            return Ok(());
        } else {
            debug!("Robot status contains {} strings", string_array.len());
        }

        // Publish each string as separate data packets
        let room = self.get_room()?;
        for (i, status_string_opt) in string_array.iter().enumerate() {
            if let Some(status_string) = status_string_opt {
                debug!("Robot-status-{}: {}", i, status_string);
                room.local_participant()
                    .publish_data(DataPacket {
                        payload: status_string.as_bytes().to_vec(),
                        topic: Some("robot-status".to_string()),
                        reliable: true, // Status updates should be reliable
                        destination_identities: vec![],
                    })
                    .await
                    .context("Failed to publish robot status")?;
            } else {
                warn!("Null string found at index {} in robot status", i);
            }
        }

        Ok(())
    }

    /// Handle action request
    async fn handle_action_request(
        &self,
        id: &DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        debug!("Handling action request for: {}", id);

        // Parse action metadata from parameters
        let action_meta = match ActionMeta::from_parameters(&metadata.parameters) {
            Some(meta) => meta,
            None => {
                warn!("Failed to parse action metadata from request parameters");
                return Ok(());
            }
        };

        // Check if action_id exists in action_map
        if !self
            .config
            .action_handle
            .contains_key(&action_meta.action_id)
        {
            debug!("Skipped local action request: {}", action_meta.action_id);
            return Ok(());
        }

        // Extract request payload as String
        let request_payload: String = data
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow::anyhow!("Expected RPC action request to be a StringArray"))?
            .value(0)
            .to_string();

        match self
            .rpc_service
            .perform_rpc(
                "agent".to_string(), // FIXME: hardcode identity
                self.config
                    .action_handle
                    .get(&action_meta.action_id)
                    .unwrap()
                    .clone(),
                request_payload.into_bytes(),
                None,
            )
            .await
        {
            Ok(response) => {
                debug!(
                    "RPC call succeed for action {}: {} bytes",
                    action_meta.action_id,
                    response.len()
                );

                // Convert response payload back to ArrowData and broadcast
                let response_data = String::from_utf8(response).expect("Invalid UTF-8 payload");
                let response_data: Arc<dyn Array> =
                    Arc::new(StringArray::from(vec![response_data]));
                let response_parameters = action_meta.to_parameters();
                let mut node_guard = self.dora_node.lock().await;
                node_guard
                    .send_output(
                        DataId::from("_response_out".to_string()),
                        response_parameters,
                        response_data,
                    )
                    .map_err(|e| anyhow::anyhow!("Failed to send RPC action response: {}", e))?;
            }
            Err(e) => {
                warn!(
                    "RPC call failed for action {}: {}",
                    action_meta.action_id, e
                );
                // TODO: Error response follow retriever action interface
            }
        }

        Ok(())
    }

    /// Handle action response
    async fn handle_action_response(
        &self,
        id: &DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        debug!("Handling action response for: {}", id);

        // Parse action metadata from parameters
        let action_meta = match ActionMeta::from_parameters(&metadata.parameters) {
            Some(meta) => meta,
            None => {
                warn!("Failed to parse action metadata from request parameters");
                return Ok(());
            }
        };

        self.action_sync.resolve_request(action_meta.uuid, data)
    }

    /// Initialize the daemon components (run with &mut self)
    pub async fn initialize(&mut self) -> Result<UnboundedReceiver<RoomEvent>> {
        self.init_components()
            .await
            .context("Failed to initialize components")?;

        self.connect().await
    }

    /// Run the main event loop (run with Arc<Self>)
    pub async fn run_event_loop(
        self: Arc<Self>,
        mut room_events: UnboundedReceiver<RoomEvent>,
        mut dora_events: EventStream,
    ) -> Result<()> {
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let mut lease_interval = tokio::time::interval(Duration::from_secs(60));

        loop {
            tokio::select! {
                // livekit
                event = room_events.recv() => {
                    if let Some(event) = event {
                        let daemon = Arc::clone(&self);
                        tokio::spawn(async move {
                            daemon.handle_room_event(event).await;
                        });
                    }
                },

                // dora events
                Some(event) = dora_events.recv_async() => {
                    let daemon = Arc::clone(&self);
                    tokio::spawn(async move {
                        if let Err(e) = daemon.handle_dora_event(event).await {
                            error!("Error handling dora event: {}", e);
                        }
                    });
                },

                // Control lease management
                _ = lease_interval.tick() => {
                    self.check_control_lease().await;
                },

                // Shutdown signal
                _ = shutdown_rx.recv() => {
                    info!("Shutting down robot daemon");
                    break;
                }
            }
        }

        Ok(())
    }
}
