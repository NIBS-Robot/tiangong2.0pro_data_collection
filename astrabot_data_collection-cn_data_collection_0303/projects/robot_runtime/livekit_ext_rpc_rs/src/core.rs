use livekit::{
    ByteStreamReader, ConnectionState, Room, RoomEvent, StreamByteOptions, StreamWriter,
};

use crate::error::{ErrorCode, ExtRpcError};
use crate::utils::{decode_bytes, proto_to_str, str_to_proto};
use livekit::id::ParticipantIdentity;
use livekit::participant::{PerformRpcData, RpcInvocationData};

use crate::handler::{
    ExtRpcHandlerInfo, ExtRpcInvocationData, DEFAULT_TIMEOUT_DURATION, LIVEKIT_RPC_BYTE_LIMIT,
};
use crate::rpc_proto;
use ::tokio::sync::oneshot;
use ::tokio_stream::StreamExt;
use dashmap::DashMap;
use log::{error, info, warn};
use prost::Message;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use tokio::time::{timeout, Duration};
use uuid::Uuid;

const ATTR_KEY: &str = "ext_rpc";

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    methods: DashMap<String, ExtRpcHandlerInfo>,
    pending_requests: HashMap<String, oneshot::Sender<rpc_proto::RpcProcessResponse>>,
    pending_responses: DashMap<String, String>,
    handlers_registered: bool,
}

pub struct ExtRpcService {
    room: Option<Arc<Room>>,
    version: String,
    shared: Arc<Shared>,
}

impl Shared {
    /// Register a method
    pub fn register_method(&self, method: String, handler: ExtRpcHandlerInfo) {
        let state = self.state.lock().unwrap();
        state.methods.insert(method, handler);
    }

    /// Get a method by name
    pub fn get_method(&self, method_name: &str) -> Option<ExtRpcHandlerInfo> {
        let state = self.state.lock().unwrap();
        state
            .methods
            .get(method_name)
            .map(|entry| entry.value().clone())
    }

    /// Get all method names
    pub fn get_method_names(&self) -> Vec<String> {
        let state = self.state.lock().unwrap();
        state
            .methods
            .iter()
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// Add a pending request
    pub fn add_pending_request(
        &self,
        request_id: String,
        sender: oneshot::Sender<rpc_proto::RpcProcessResponse>,
    ) {
        let mut state = self.state.lock().unwrap();
        state.pending_requests.insert(request_id, sender);
    }

    /// Remove a pending request
    pub fn remove_pending_request(
        &self,
        request_id: &str,
    ) -> Option<oneshot::Sender<rpc_proto::RpcProcessResponse>> {
        let mut state = self.state.lock().unwrap();
        state.pending_requests.remove(request_id)
    }

    /// Get all pending requests
    pub fn get_pending_requests(
        &self,
    ) -> HashMap<String, oneshot::Sender<rpc_proto::RpcProcessResponse>> {
        let mut state = self.state.lock().unwrap();
        state.pending_requests.drain().collect()
    }

    /// Add a pending response
    pub fn add_pending_response(&self, request_id: String, method: String) {
        let state = self.state.lock().unwrap();
        state.pending_responses.insert(request_id, method);
    }

    /// Get a pending response
    pub fn get_pending_response(&self, request_id: &str) -> Option<String> {
        let state = self.state.lock().unwrap();
        state
            .pending_responses
            .get(request_id)
            .map(|entry| entry.value().clone())
    }

    /// Remove a pending response
    pub fn remove_pending_response(&self, request_id: &str) -> Option<String> {
        let state = self.state.lock().unwrap();
        state
            .pending_responses
            .remove(request_id)
            .map(|(_, value)| value)
    }

    /// Clear all pending responses
    pub fn clear_pending_responses(&self) {
        let state = self.state.lock().unwrap();
        state.pending_responses.clear();
    }

    /// Clear all pending requests
    pub fn clear_pending_requests(&self) {
        let mut state = self.state.lock().unwrap();
        state.pending_requests.clear();
    }

    pub fn are_handlers_registered(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.handlers_registered
    }

    pub fn set_handlers_registered(&self, value: bool) {
        let mut state = self.state.lock().unwrap();
        state.handlers_registered = value;
    }
}

impl Default for ExtRpcService {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtRpcService {
    pub fn new() -> Self {
        Self {
            room: None,
            version: crate::VERSION.to_string(),
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    methods: DashMap::new(),
                    pending_requests: HashMap::new(),
                    pending_responses: DashMap::new(),
                    handlers_registered: false,
                }),
            }),
        }
    }

    fn register_handlers(room: Arc<Room>, version: String, shared: Arc<Shared>) {
        // Register RPC and stream handlers
        if shared.are_handlers_registered() {
            return;
        }

        shared.set_handlers_registered(true);
        let shared_clone = shared.clone();

        room.local_participant()
            .register_rpc_method("_rpc_handshake".to_string(), move |data| {
                let shared = shared_clone.clone();
                let version = version.clone();

                Box::pin(async move {
                    Self::handle_rpc_handshake(data, shared, version)
                        .await
                        .map_err(|e| e.into())
                })
            });

        let shared_clone = shared.clone();

        room.local_participant()
            .register_rpc_method("_rpc_process".to_string(), move |data| {
                let shared = shared_clone.clone();

                Box::pin(async move {
                    Self::handle_rpc_process(data, shared)
                        .await
                        .map_err(|e| e.into())
                })
            });

        let shared_clone = shared.clone();
        let mut subscription = room.subscribe();

        // Spawn a task to handle byte stream events
        tokio::spawn(async move {
            while let Some(event) = subscription.recv().await {
                if let RoomEvent::ByteStreamOpened {
                    reader,
                    topic,
                    participant_identity,
                } = event
                {
                    let Some(reader) = reader.take() else {
                        continue;
                    };

                    if topic == "_stream_request" {
                        // Handle stream request
                        let req_shared = shared_clone.clone();
                        let room_clone = room.clone();
                        Self::on_stream_request(
                            reader,
                            participant_identity.to_string(),
                            req_shared,
                            room_clone,
                        );
                    } else if topic == "_stream_response" {
                        // Handle stream response
                        let resp_shared = shared.clone();
                        Self::on_stream_response(
                            reader,
                            participant_identity.to_string(),
                            resp_shared,
                        );
                    }
                }
            }
        });
    }

    fn drain_pending_tasks(shared: Arc<Shared>) {
        // Cleanup pending requests and responses
        let mut pending_requests = shared.get_pending_requests();
        if !pending_requests.is_empty() {
            for (request_id, sender) in pending_requests.drain() {
                let _ = sender.send(rpc_proto::RpcProcessResponse {
                    id: request_id,
                    result: Some(rpc_proto::rpc_process_response::Result::Error(
                        ExtRpcError::_built_in(ErrorCode::ResponseCanceled, None)._to_proto(),
                    )),
                });
            }
        }
        shared.clear_pending_requests();
        shared.clear_pending_responses();
    }

    fn on_stream_request(
        reader: ByteStreamReader,
        participant_identity: String,
        shared: Arc<Shared>,
        room: Arc<Room>,
    ) {
        let shared_clone = shared.clone();
        let room_clone = room.clone();
        // Launch background task to handle stream request
        tokio::spawn(async move {
            let _ =
                Self::handle_stream_request(reader, participant_identity, shared_clone, room_clone)
                    .await;
        });
    }

    fn on_stream_response(
        reader: ByteStreamReader,
        participant_identity: String,
        shared: Arc<Shared>,
    ) {
        let shared_clone = shared.clone();
        // Launch background task to handle stream response
        tokio::spawn(async move {
            let _ = Self::handle_stream_response(reader, participant_identity, shared_clone).await;
        });
    }

    async fn handle_rpc_handshake(
        data: RpcInvocationData,
        shared: Arc<Shared>,
        version: String,
    ) -> Result<String, ExtRpcError> {
        // Handle incoming handshake request
        let mut handshake_resp = rpc_proto::RpcHandshakeResponse::default();

        let handshake_req = match str_to_proto::<rpc_proto::RpcHandshakeRequest>(data.payload) {
            Ok(req) => req,
            Err(e) => {
                handshake_resp.error = Some(e._to_proto());
                return proto_to_str(&handshake_resp);
            }
        };

        handshake_resp.id = handshake_req.id.clone();
        let method = shared.get_method(&handshake_req.method);
        info!(
            "Handshaked\tmethod {}\tfor request {}",
            handshake_req.method, handshake_req.id
        );

        if handshake_req.version != version {
            let error = ExtRpcError::_built_in(ErrorCode::VersionNotSync, None);
            handshake_resp.error = Some(error._to_proto());
            return proto_to_str(&handshake_resp);
        }

        if method.is_none() {
            let error = ExtRpcError::_built_in(ErrorCode::MethodNotFound, None);
            handshake_resp.error = Some(error._to_proto());
            return proto_to_str(&handshake_resp);
        }

        let method_info = method.unwrap();
        shared.add_pending_response(handshake_req.id.clone(), handshake_req.method.clone());

        if method_info.expect_large_payload {
            handshake_resp.use_stream = true;
        }

        proto_to_str(&handshake_resp)
    }

    async fn handle_rpc_process(
        data: RpcInvocationData,
        shared: Arc<Shared>,
    ) -> Result<String, ExtRpcError> {
        // Handle incoming process request
        let mut process_resp = rpc_proto::RpcProcessResponse::default();

        let process_req = match str_to_proto::<rpc_proto::RpcProcessRequest>(data.payload) {
            Ok(req) => req,
            Err(e) => {
                process_resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                    e._to_proto(),
                ));
                return proto_to_str(&process_resp);
            }
        };

        process_resp =
            Self::get_response(data.caller_identity.to_string(), process_req, shared).await?;

        proto_to_str(&process_resp)
    }

    async fn handle_stream_request(
        reader: ByteStreamReader,
        participant_identity: String,
        shared: Arc<Shared>,
        room: Arc<Room>,
    ) -> Result<(), ExtRpcError> {
        // Handle incoming stream request
        let mut stream_resp = rpc_proto::RpcProcessResponse::default();

        let stream_byte = match Self::read_stream_bytes(reader).await {
            Ok(bytes) => bytes,
            Err(e) => {
                stream_resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                    e._to_proto(),
                ));
                Vec::new()
            }
        };

        if !stream_byte.is_empty() {
            let utf8_string = decode_bytes(stream_byte)?;
            match str_to_proto::<rpc_proto::RpcProcessRequest>(utf8_string) {
                Ok(req) => {
                    match Self::get_response(participant_identity.clone(), req, shared).await {
                        Ok(resp) => stream_resp = resp,
                        Err(e) => {
                            stream_resp.result = Some(
                                rpc_proto::rpc_process_response::Result::Error(e._to_proto()),
                            );
                        }
                    };
                }
                Err(e) => {
                    stream_resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                        e._to_proto(),
                    ));
                }
            }
        }

        if let Err(e) = Self::write_stream_bytes(
            stream_resp.encode_to_vec(),
            format!("_stream_response_{}", stream_resp.clone().id),
            "_stream_response".to_string(),
            participant_identity.clone(),
            room,
        )
        .await
        {
            error!(
                "Failed to write stream to {}: {}",
                participant_identity,
                e.data.as_deref().unwrap_or_default()
            );
        } else {
            info!("Sent stream response back to {participant_identity}");
        }

        Ok(())
    }

    async fn handle_stream_response(
        reader: ByteStreamReader,
        participant_identity: String,
        shared: Arc<Shared>,
    ) -> Result<(), ExtRpcError> {
        // Handle incoming stream response
        let stream_byte = match Self::read_stream_bytes(reader).await {
            Ok(bytes) => bytes,
            Err(e) => {
                error!("Failed to read stream from {participant_identity}: {e}",);
                Vec::new()
            }
        };

        if !stream_byte.is_empty() {
            let utf8_string = decode_bytes(stream_byte)?;

            match str_to_proto::<rpc_proto::RpcProcessResponse>(utf8_string) {
                Ok(resp) => {
                    info!("Received stream response for request from {participant_identity}",);

                    let request_id = resp.id.clone();
                    let tx_opt = shared.remove_pending_request(&request_id);
                    match tx_opt {
                        Some(tx) => {
                            if tx.is_closed() {
                                warn!("Stream promise already fulfilled");
                            } else {
                                info!("Set result for request {request_id}");
                                let _ = tx.send(resp);
                            }
                        }
                        None => {
                            warn!("Stream promise already fulfilled");
                        }
                    };
                }
                Err(e) => {
                    error!(
                        "Failed to read stream from {}: {}",
                        participant_identity,
                        e.data.as_deref().unwrap_or_default()
                    );
                    return Err(e);
                }
            }
        }

        Ok(())
    }

    async fn get_response(
        identity: String,
        request: rpc_proto::RpcProcessRequest,
        shared: Arc<Shared>,
    ) -> Result<rpc_proto::RpcProcessResponse, ExtRpcError> {
        // Invoke handler and retrieve response
        let mut response = rpc_proto::RpcProcessResponse {
            id: request.id.clone(),
            ..Default::default()
        };

        let method = shared.get_pending_response(&request.id);
        if method.is_none() {
            shared.remove_pending_response(&request.id);
            return Err(ExtRpcError::_built_in(ErrorCode::ReqIdNotFound, None));
        }
        let method = method.unwrap();

        let handler_info = shared.get_method(&method);
        if handler_info.is_none() {
            shared.remove_pending_response(&request.id);
            return Err(ExtRpcError::_built_in(ErrorCode::MethodNotFound, None));
        }
        let handler_info = handler_info.unwrap();

        let process_data = ExtRpcInvocationData {
            request_id: request.id.clone(),
            caller_identity: identity,
            payload: request.payload,
            timeout_ms: request.timeout_ms as u32, // TODO: Change int32 to uint32 in proto
        };
        info!("Invoked for request {}", request.id);
        let handler = handler_info.handler.clone();
        let output = (handler)(process_data).await.map_err(|e| {
            let err = ExtRpcError::_built_in(ErrorCode::MethodException, Some(e.to_string()));
            shared.remove_pending_response(&request.id);
            err
        })?;

        response.result = Some(rpc_proto::rpc_process_response::Result::Payload(output));

        info!("Completed for request {}", request.id);

        shared.remove_pending_response(&request.id);

        Ok(response)
    }

    async fn read_stream_bytes(mut reader: ByteStreamReader) -> Result<Vec<u8>, ExtRpcError> {
        // Read bytes from stream
        let mut payload = Vec::new();
        while let Some(chunk_result) = reader.next().await {
            let chunk = chunk_result.map_err(|e| {
                ExtRpcError::_built_in(ErrorCode::ByteStreamError, Some(e.to_string()))
            })?;
            payload.extend_from_slice(&chunk);
        }
        Ok(payload)
    }

    async fn write_stream_bytes(
        data: Vec<u8>,
        name: String,
        topic: String,
        identity: String,
        room: Arc<Room>,
    ) -> Result<(), ExtRpcError> {
        // Write bytestream with exception handling
        let stream_options = StreamByteOptions {
            topic,
            name: Some(name),
            destination_identities: vec![ParticipantIdentity(identity)],
            ..Default::default()
        };

        let writer = room
            .local_participant()
            .stream_bytes(stream_options.clone())
            .await
            .map_err(|e| ExtRpcError::_built_in(ErrorCode::ByteStreamError, Some(e.to_string())))?;

        if let Err(e) = writer.write(data.as_slice()).await {
            let _ = writer.close().await;
            return Err(ExtRpcError::_built_in(
                ErrorCode::ByteStreamError,
                Some(e.to_string()),
            ));
        }
        //writer.close().await;
        Ok(())
    }

    fn check_process_response(
        &self,
        request_id: String,
        response: rpc_proto::RpcProcessResponse,
    ) -> Result<(), ExtRpcError> {
        // Check response error and id match
        match &response.result {
            Some(rpc_proto::rpc_process_response::Result::Error(error)) => {
                Err(ExtRpcError::_from_proto(error.clone()))
            }
            Some(rpc_proto::rpc_process_response::Result::Payload(_payload)) => {
                if response.id != request_id {
                    Err(ExtRpcError::_built_in(ErrorCode::ReqIdNotMatch, None))
                } else {
                    Ok(())
                }
            }
            None => Ok(()),
        }
    }

    fn check_handshake_response(
        &self,
        request_id: String,
        response: rpc_proto::RpcHandshakeResponse,
    ) -> Result<(), ExtRpcError> {
        // Check handshake response for optional error
        if let Some(error) = response.error {
            return Err(ExtRpcError::_from_proto(error));
        }
        if response.id != request_id {
            return Err(ExtRpcError::_built_in(ErrorCode::ReqIdNotMatch, None));
        }
        Ok(())
    }

    fn enforce_connection(&self) -> Result<(), ExtRpcError> {
        // Enforce room connection, raise error if not connected

        if !self
            .room
            .as_ref()
            .map(|room| room.connection_state() == ConnectionState::Connected)
            .unwrap_or(false)
        {
            error!("This function can only be called after room is connected");
            return Err(ExtRpcError::_built_in(ErrorCode::ExecutionOrderError, None));
        }
        Ok(())
    }

    pub fn setup_room(&mut self, shared_room: Arc<Room>) {
        // Setup room reference and event handler
        // Note: Prefer to call BEFORE room connection
        let is_connected = shared_room.connection_state() == ConnectionState::Connected;
        self.room = Some(shared_room.clone());

        if is_connected {
            Self::register_handlers(
                shared_room.clone(),
                self.version.clone(),
                self.shared.clone(),
            );
            info!("ExtRpcService Connected");
        }

        // TODO: Add event handler for connection state change
        let mut subscription = self.room.as_ref().unwrap().clone().subscribe();
        let shared = self.shared.clone();
        let version = self.version.clone();
        tokio::spawn(async move {
            while let Some(event) = subscription.recv().await {
                if let RoomEvent::ConnectionStateChanged(state) = event {
                    let version_clone = version.clone();
                    let shared_clone = shared.clone();
                    let shared_room_clone = shared_room.clone();
                    Self::on_state_changed(state, shared_room_clone, version_clone, shared_clone);
                }
            }
        });
    }

    fn on_state_changed(
        state: ConnectionState,
        room: Arc<Room>,
        version: String,
        shared: Arc<Shared>,
    ) {
        if state == ConnectionState::Connected {
            Self::register_handlers(room, version, shared);
            info!("ExtRpcService Connected");
        } else if state == ConnectionState::Disconnected {
            Self::drain_pending_tasks(shared);
            info!("ExtRpcService Disconnected");
        }
    }

    pub fn register_method(
        &mut self,
        method: String,
        handler: impl Fn(
                ExtRpcInvocationData,
            ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>>
            + Send
            + Sync
            + 'static,
        expect_large_payload: bool,
    ) {
        // Register an RPC method handler
        self.shared.register_method(
            method.clone(),
            ExtRpcHandlerInfo::new(Arc::new(handler), expect_large_payload),
        );
        info!("Registered RPC method: {method}");
    }

    pub async fn set_local_methods(&self) -> Result<(), ExtRpcError> {
        // Update the available RPC method names for the local participant
        // Note: MUST CALL AFTER room connection
        self.enforce_connection()?;

        let method_keys = self.shared.get_method_names();
        info!("setting local methods: {method_keys:?}");

        let room = self.room.as_ref();
        if let Some(room) = room {
            let methods_json = serde_json::to_string(&method_keys).map_err(|e| {
                ExtRpcError::_built_in(ErrorCode::UnknownError, Some(e.to_string()))
            })?;

            room.local_participant()
                .set_attributes(HashMap::from([(ATTR_KEY.to_string(), methods_json)]))
                .await
                .map_err(|e| {
                    ExtRpcError::_built_in(ErrorCode::UnknownError, Some(e.to_string()))
                })?;
        }
        Ok(())
    }

    pub fn get_remote_methods(&self) -> Result<DashMap<String, Vec<String>>, ExtRpcError> {
        // Retrieve the available RPC method names for each remote participant
        // Note: MUST CALL AFTER room connection
        self.enforce_connection()?;

        let methods: DashMap<String, Vec<String>> = DashMap::new();

        let room = self.room.as_ref();
        if let Some(room) = room {
            for (identity, participant) in room.remote_participants().iter() {
                if let Some(avail) = participant.attributes().get(ATTR_KEY) {
                    let method_keys: Vec<String> = serde_json::from_str(avail).map_err(|e| {
                        ExtRpcError::_built_in(ErrorCode::UnknownError, Some(e.to_string()))
                    })?;
                    methods.insert(identity.to_string().clone(), method_keys);
                } else {
                    methods.insert(identity.to_string().clone(), Vec::new());
                }
            }
        }
        Ok(methods)
    }

    pub async fn perform_rpc(
        &self,
        identity: String,
        method: String,
        payload: Vec<u8>,
        timeout_ms: Option<u32>,
    ) -> Result<Vec<u8>, ExtRpcError> {
        // Initiate an Extended RPC call to a remote participant

        // Generate unique request ID
        let request_id = Uuid::new_v4().to_string();

        // Configure timeout duration
        let timeout_ms = timeout_ms.unwrap_or(DEFAULT_TIMEOUT_DURATION);

        // Initiate RPC handshake
        let use_stream = self
            .perform_rpc_handshake(request_id.clone(), identity.clone(), method)
            .await?;

        // Dynamic RPC process
        self.perform_rpc_process(request_id, identity, payload, use_stream, timeout_ms)
            .await
    }

    async fn perform_rpc_handshake(
        &self,
        request_id: String,
        identity: String,
        method: String,
    ) -> Result<bool, ExtRpcError> {
        // Send handshake request and check handshake response

        // Prepare handshake request
        let handshake_req_proto = rpc_proto::RpcHandshakeRequest {
            id: request_id.clone(),
            method,
            version: self.version.clone(),
        };
        let handshake_req = proto_to_str(&handshake_req_proto)?;

        // Send handshake request to destination
        let perform_rpc_data = PerformRpcData {
            destination_identity: identity,
            method: "_rpc_handshake".to_string(),
            payload: handshake_req,
            ..Default::default()
        };

        // Enforce connection
        self.enforce_connection()?;

        let binding = self.room.as_ref().unwrap().local_participant();
        let handshake_resp = binding
            .perform_rpc(perform_rpc_data)
            .await
            .map_err(ExtRpcError::_from_livekit)?;

        // Check handshake response for optional error
        let handshake_resp_proto = str_to_proto::<rpc_proto::RpcHandshakeResponse>(handshake_resp)?;
        self.check_handshake_response(request_id, handshake_resp_proto.clone())?;
        Ok(handshake_resp_proto.use_stream)
    }

    async fn perform_rpc_process(
        &self,
        request_id: String,
        identity: String,
        payload: Vec<u8>,
        use_stream: bool,
        timeout_ms: u32,
    ) -> Result<Vec<u8>, ExtRpcError> {
        // Send process request, select process mode, and check process response
        let process_req = rpc_proto::RpcProcessRequest {
            id: request_id.clone(),
            payload: payload.clone(),
            timeout_ms: timeout_ms as i32, // TODO: Change int32 to uint32 in proto
        };

        let process_req_bytes = process_req.encode_to_vec();

        let process_resp = if process_req_bytes.len() > LIVEKIT_RPC_BYTE_LIMIT as usize
            || use_stream
        {
            info!("Performing bytestream for request {request_id}");
            self.process_via_bytestream(request_id.clone(), identity, process_req_bytes, timeout_ms)
                .await?
        } else {
            info!("Performing RPC for request {request_id}");
            self.process_via_rpc(identity, process_req_bytes, timeout_ms)
                .await?
        };

        self.check_process_response(request_id, process_resp.clone())?;

        match &process_resp.result {
            Some(rpc_proto::rpc_process_response::Result::Payload(payload)) => Ok(payload.clone()),
            Some(rpc_proto::rpc_process_response::Result::Error(error)) => {
                Err(ExtRpcError::_from_proto(error.clone()))
            }
            None => Err(ExtRpcError::_built_in(
                ErrorCode::UnknownError,
                Some("Response has no payload or error".to_string()),
            )),
        }
    }

    async fn process_via_rpc(
        &self,
        identity: String,
        payload: Vec<u8>,
        timeout_ms: u32,
    ) -> Result<rpc_proto::RpcProcessResponse, ExtRpcError> {
        // Process a request using built-in RPC
        let mut resp = rpc_proto::RpcProcessResponse::default();

        let perform_rpc_data = PerformRpcData {
            destination_identity: identity,
            method: "_rpc_process".to_string(),
            payload: decode_bytes(payload)?,
            response_timeout: Duration::from_millis(timeout_ms as u64),
        };
        let binding = self.room.as_ref().unwrap().local_participant();
        match binding.perform_rpc(perform_rpc_data).await {
            Ok(resp_str) => {
                let resp = str_to_proto::<rpc_proto::RpcProcessResponse>(resp_str)?;
                Ok(resp)
            }
            Err(e) => {
                resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                    ExtRpcError::_from_livekit(e)._to_proto(),
                ));
                Ok(resp)
            }
        }
    }

    async fn process_via_bytestream(
        &self,
        request_id: String,
        identity: String,
        payload: Vec<u8>,
        timeout_ms: u32,
    ) -> Result<rpc_proto::RpcProcessResponse, ExtRpcError> {
        // Process a request using bytestream method
        let mut resp = rpc_proto::RpcProcessResponse::default();

        let (tx, rx) = oneshot::channel::<rpc_proto::RpcProcessResponse>();

        self.shared.add_pending_request(request_id.clone(), tx);
        let room = self.room.as_ref().cloned();

        if let Some(room) = room.clone() {
            match Self::write_stream_bytes(
                payload,
                request_id.clone(),
                "_stream_request".to_string(),
                identity,
                room,
            )
            .await
            {
                Ok(_) => match timeout(Duration::from_millis(timeout_ms as u64), rx).await {
                    Ok(Ok(response)) => {
                        resp = response;
                    }
                    Ok(Err(e)) => {
                        resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                            ExtRpcError::_built_in(ErrorCode::UnknownError, Some(e.to_string()))
                                ._to_proto(),
                        ));
                    }
                    Err(_) => {
                        resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                            ExtRpcError::_built_in(ErrorCode::ResponseTimeout, None)._to_proto(),
                        ));
                    }
                },
                Err(e) => {
                    resp.result = Some(rpc_proto::rpc_process_response::Result::Error(
                        e._to_proto(),
                    ));
                }
            }

            self.shared.remove_pending_request(&request_id);
        }
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handler::ExtRpcHandlerInfo;
    use std::collections::HashMap;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;

    // Mock handler for testing
    fn mock_handler(
        data: ExtRpcInvocationData,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
        Box::pin(async move {
            let response = format!(
                "Mock response for {} from {}",
                data.request_id, data.caller_identity
            );
            Ok(response.into_bytes())
        })
    }

    // Mock handler that returns None
    #[allow(dead_code)]
    fn mock_handler_none(
        _data: ExtRpcInvocationData,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    // Mock handler that returns an error
    #[allow(dead_code)]
    fn mock_handler_error(
        _data: ExtRpcInvocationData,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
        Box::pin(async move {
            Err(ExtRpcError::_built_in(
                ErrorCode::MethodException,
                Some("Test error".to_string()),
            ))
        })
    }

    // Mock handler for large payload
    #[allow(dead_code)]
    fn mock_large_handler(
        data: ExtRpcInvocationData,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
        Box::pin(async move {
            let response = format!(
                "Large response for {}: {} bytes",
                data.request_id,
                data.payload.len()
            );
            Ok(response.into_bytes())
        })
    }

    #[test]
    fn test_shared_register_and_get_method() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        let handler_info = ExtRpcHandlerInfo::new(Arc::new(mock_handler), false);
        shared.register_method("test_method".to_string(), handler_info.clone());

        let retrieved = shared.get_method("test_method");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().expect_large_payload, false);
    }

    #[test]
    fn test_shared_get_method_names() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        shared.register_method(
            "method1".to_string(),
            ExtRpcHandlerInfo::new(Arc::new(mock_handler), false),
        );
        shared.register_method(
            "method2".to_string(),
            ExtRpcHandlerInfo::new(Arc::new(mock_handler), false),
        );

        let method_names = shared.get_method_names();
        assert_eq!(method_names.len(), 2);
        assert!(method_names.contains(&"method1".to_string()));
        assert!(method_names.contains(&"method2".to_string()));
    }

    #[test]
    fn test_shared_pending_requests() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        let (tx, _rx) = oneshot::channel::<rpc_proto::RpcProcessResponse>();
        shared.add_pending_request("req1".to_string(), tx);

        let retrieved = shared.remove_pending_request("req1");
        assert!(retrieved.is_some());

        let retrieved = shared.remove_pending_request("req1");
        assert!(retrieved.is_none());
    }

    #[test]
    fn test_shared_pending_responses() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        shared.add_pending_response("req1".to_string(), "method1".to_string());

        let retrieved = shared.get_pending_response("req1");
        assert_eq!(retrieved, Some("method1".to_string()));

        let removed = shared.remove_pending_response("req1");
        assert_eq!(removed, Some("method1".to_string()));

        let retrieved = shared.get_pending_response("req1");
        assert!(retrieved.is_none());
    }

    #[test]
    fn test_shared_clear_all() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        // Add some data
        let (tx, _rx) = oneshot::channel::<rpc_proto::RpcProcessResponse>();
        shared.add_pending_request("req1".to_string(), tx);
        shared.add_pending_response("req1".to_string(), "method1".to_string());

        // Clear all
        shared.clear_pending_requests();
        shared.clear_pending_responses();

        // Verify cleared
        assert!(shared.get_pending_response("req1").is_none());
        let pending_requests = shared.get_pending_requests();
        assert!(pending_requests.is_empty());
    }

    #[test]
    fn test_ext_rpc_service_new() {
        let service = ExtRpcService::new();

        assert!(service.room.is_none());
        assert_eq!(service.version, crate::VERSION);
        assert!(!service.shared.are_handlers_registered());
    }

    #[test]
    fn test_ext_rpc_service_register_method() {
        let mut service = ExtRpcService::new();
        service.register_method("test_method".to_string(), mock_handler, false);

        let method_info = service.shared.get_method("test_method");
        assert!(method_info.is_some());
        assert!(!method_info.unwrap().expect_large_payload);
    }

    #[test]
    fn test_ext_rpc_service_enforce_connection_no_room() {
        let service = ExtRpcService::new();
        let result = service.enforce_connection();
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::ExecutionOrderError.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_check_process_response_success() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcProcessResponse {
            id: "req1".to_string(),
            result: Some(rpc_proto::rpc_process_response::Result::Payload(
                b"success".to_vec(),
            )),
        };

        let result = service.check_process_response("req1".to_string(), response);
        assert!(result.is_ok());
    }

    #[test]
    fn test_check_process_response_id_mismatch() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcProcessResponse {
            id: "req1".to_string(),
            result: Some(rpc_proto::rpc_process_response::Result::Payload(
                b"success".to_vec(),
            )),
        };

        let result = service.check_process_response("req2".to_string(), response);
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::ReqIdNotMatch.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_check_process_response_error() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcProcessResponse {
            id: "req1".to_string(),
            result: Some(rpc_proto::rpc_process_response::Result::Error(
                ExtRpcError::_built_in(ErrorCode::MethodNotFound, None)._to_proto(),
            )),
        };

        let result = service.check_process_response("req1".to_string(), response);
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::MethodNotFound.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_check_handshake_response_success() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcHandshakeResponse {
            id: "req1".to_string(),
            error: None,
            use_stream: false,
        };

        let result = service.check_handshake_response("req1".to_string(), response);
        assert!(result.is_ok());
    }

    #[test]
    fn test_check_handshake_response_error() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcHandshakeResponse {
            id: "req1".to_string(),
            error: Some(ExtRpcError::_built_in(ErrorCode::MethodNotFound, None)._to_proto()),
            use_stream: false,
        };

        let result = service.check_handshake_response("req1".to_string(), response);
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::MethodNotFound.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_check_handshake_response_id_mismatch() {
        let service = ExtRpcService::new();

        let response = rpc_proto::RpcHandshakeResponse {
            id: "req1".to_string(),
            error: None,
            use_stream: false,
        };

        let result = service.check_handshake_response("req2".to_string(), response);
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::ReqIdNotMatch.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_ext_rpc_service_drain_pending_tasks() {
        let service = ExtRpcService::new();

        // Add a pending request
        let (tx, _rx) = oneshot::channel::<rpc_proto::RpcProcessResponse>();
        service.shared.add_pending_request("req1".to_string(), tx);

        // Add a pending response
        service
            .shared
            .add_pending_response("req1".to_string(), "method1".to_string());

        // Drain pending tasks
        ExtRpcService::drain_pending_tasks(service.shared.clone());

        // Verify cleared
        assert!(service.shared.get_pending_response("req1").is_none());
        let pending_requests = service.shared.get_pending_requests();
        assert!(pending_requests.is_empty());
    }

    #[tokio::test]
    async fn test_ext_rpc_service_set_local_methods_no_room() {
        let service = ExtRpcService::new();

        let result = service.set_local_methods().await;
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::ExecutionOrderError.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[test]
    fn test_ext_rpc_service_get_remote_methods_no_room() {
        let service = ExtRpcService::new();

        let result = service.get_remote_methods();
        assert!(result.is_err());

        match result {
            Err(e) => assert_eq!(e.code, ErrorCode::ExecutionOrderError.error_code()),
            _ => panic!("Expected error"),
        }
    }

    #[tokio::test]
    async fn test_ext_rpc_service_perform_rpc_no_room() {
        let service = ExtRpcService::new();

        let result = service
            .perform_rpc(
                "alice".to_string(),
                "test_method".to_string(),
                b"payload".to_vec(),
                None,
            )
            .await;

        assert!(result.is_err());
    }

    #[test]
    fn test_constants() {
        assert_eq!(ATTR_KEY, "ext_rpc");
    }

    #[test]
    fn test_shared_state_initialization() {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                methods: DashMap::new(),
                pending_requests: HashMap::new(),
                pending_responses: DashMap::new(),
                handlers_registered: false,
            }),
        });

        assert_eq!(shared.get_method_names().len(), 0);
        let pending_requests = shared.get_pending_requests();
        assert!(pending_requests.is_empty());
        assert!(shared.get_pending_response("nonexistent").is_none());
        assert!(!shared.are_handlers_registered());
    }

    #[test]
    fn test_ext_rpc_service_version() {
        let service = ExtRpcService::new();
        assert_eq!(service.version, crate::VERSION);
    }

    #[test]
    fn test_ext_rpc_service_handlers_registered_initial_state() {
        let service = ExtRpcService::new();
        assert!(!service.shared.are_handlers_registered());
    }
}
