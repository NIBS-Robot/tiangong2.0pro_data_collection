// Action synchronization module for robotd

use anyhow::Result;
use dashmap::DashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::time::timeout;
use tracing::{debug, warn};
use uuid::Uuid;

/// Action metadata for tracking and coordination
#[derive(Debug, Clone)]
pub struct ActionMeta {
    /// Unique identifier for action instance
    pub uuid: Uuid,
    /// Unique identifier for action type
    pub action_id: String,
}

impl ActionMeta {
    /// Parse ActionMeta from dora metadata parameters
    pub fn from_parameters(parameters: &dora_node_api::MetadataParameters) -> Option<Self> {
        use dora_node_api::Parameter;

        // Extract UUID parameter
        let uuid_str = match parameters.get("uuid") {
            Some(Parameter::String(uuid_str)) => uuid_str,
            _ => {
                warn!("Missing or invalid 'uuid' parameter in metadata");
                return None;
            }
        };

        // Parse UUID from string
        let uuid = match Uuid::parse_str(uuid_str) {
            Ok(uuid) => uuid,
            Err(e) => {
                warn!("Failed to parse UUID '{}': {}", uuid_str, e);
                return None;
            }
        };

        // Extract action_id parameter
        let action_id = match parameters.get("action_id") {
            Some(Parameter::String(action_id)) => action_id.clone(),
            _ => {
                warn!("Missing or invalid 'action_id' parameter in metadata");
                return None;
            }
        };

        Some(ActionMeta { uuid, action_id })
    }

    /// Create metadata parameters from ActionMeta
    pub fn to_parameters(&self) -> dora_node_api::MetadataParameters {
        use dora_node_api::Parameter;

        let mut parameters = dora_node_api::MetadataParameters::new();
        parameters.insert("uuid".to_string(), Parameter::String(self.uuid.to_string()));
        parameters.insert(
            "action_id".to_string(),
            Parameter::String(self.action_id.clone()),
        );
        parameters
    }
}

/// Thread-safe action synchronization for request-response patterns
#[derive(Debug)]
pub struct ActionSync<T> {
    /// Pending action responses indexed by UUID
    pending: Arc<DashMap<Uuid, oneshot::Sender<T>>>,
}

impl<T> Clone for ActionSync<T> {
    fn clone(&self) -> Self {
        Self {
            pending: Arc::clone(&self.pending),
        }
    }
}

impl<T: Send + 'static> Default for ActionSync<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> ActionSync<T> {
    /// Create a new ActionSync instance
    pub fn new() -> Self {
        Self {
            pending: Arc::new(DashMap::new()),
        }
    }

    /// Register a new action request and return receiver for its response
    pub fn create_request(&self, id: Uuid) -> oneshot::Receiver<T> {
        let (tx, rx) = oneshot::channel();
        self.pending.insert(id, tx);
        debug!("Current pending action size {}", self.pending.len());
        rx
    }

    /// Send response to action request, removing it from pending list
    pub fn resolve_request(&self, id: Uuid, value: T) -> Result<()> {
        if let Some((_, tx)) = self.pending.remove(&id) {
            tx.send(value)
                .map_err(|_| anyhow::anyhow!("Action receiver dropped"))?;
        } else {
            warn!("No pending action with UUID {}", id);
        }
        Ok(())
    }

    /// Wait for action response with timeout, cleaning up on failure
    /// Requires the receiver to be created beforehand via create_request
    pub async fn wait_for_response(
        &self,
        rx: oneshot::Receiver<T>,
        id: Uuid,
        timeout_dura: Duration,
    ) -> Result<T> {
        match timeout(timeout_dura, rx).await {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(_)) => {
                self.pending.remove(&id);
                Err(anyhow::anyhow!("Action sender dropped"))
            }
            Err(_) => {
                self.pending.remove(&id);
                Err(anyhow::anyhow!("Action timeout after {:?}", timeout_dura))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dora_node_api::{MetadataParameters, Parameter};

    /// Test ActionMeta parsing from valid metadata parameters
    #[test]
    fn test_action_meta_from_valid_parameters() {
        let uuid = Uuid::new_v4();
        let action_id = "test_action".to_string();

        let mut parameters = MetadataParameters::new();
        parameters.insert("uuid".to_string(), Parameter::String(uuid.to_string()));
        parameters.insert(
            "action_id".to_string(),
            Parameter::String(action_id.clone()),
        );

        let action_meta = ActionMeta::from_parameters(&parameters);

        assert!(action_meta.is_some());
        let meta = action_meta.unwrap();
        assert_eq!(meta.uuid, uuid);
        assert_eq!(meta.action_id, action_id);
    }

    /// Test ActionMeta parsing with missing uuid parameter
    #[test]
    fn test_action_meta_missing_uuid() {
        let mut parameters = MetadataParameters::new();
        parameters.insert(
            "action_id".to_string(),
            Parameter::String("test_action".to_string()),
        );

        let action_meta = ActionMeta::from_parameters(&parameters);
        assert!(action_meta.is_none());
    }

    /// Test ActionMeta parsing with missing action_id parameter
    #[test]
    fn test_action_meta_missing_action_id() {
        let uuid = Uuid::new_v4();
        let mut parameters = MetadataParameters::new();
        parameters.insert("uuid".to_string(), Parameter::String(uuid.to_string()));

        let action_meta = ActionMeta::from_parameters(&parameters);
        assert!(action_meta.is_none());
    }

    /// Test ActionMeta parsing with invalid uuid format
    #[test]
    fn test_action_meta_invalid_uuid() {
        let mut parameters = MetadataParameters::new();
        parameters.insert(
            "uuid".to_string(),
            Parameter::String("invalid-uuid".to_string()),
        );
        parameters.insert(
            "action_id".to_string(),
            Parameter::String("test_action".to_string()),
        );

        let action_meta = ActionMeta::from_parameters(&parameters);
        assert!(action_meta.is_none());
    }

    /// Test ActionMeta parsing with wrong parameter types
    #[test]
    fn test_action_meta_wrong_parameter_types() {
        let mut parameters = MetadataParameters::new();
        parameters.insert("uuid".to_string(), Parameter::ListInt(vec![1, 2, 3]));
        parameters.insert("action_id".to_string(), Parameter::ListInt(vec![4, 5, 6]));

        let action_meta = ActionMeta::from_parameters(&parameters);
        assert!(action_meta.is_none());
    }

    /// Test ActionMeta to_parameters conversion
    #[test]
    fn test_action_meta_to_parameters() {
        let uuid = Uuid::new_v4();
        let action_id = "test_action".to_string();

        let action_meta = ActionMeta {
            uuid,
            action_id: action_id.clone(),
        };

        let parameters = action_meta.to_parameters();

        // Verify parameters contain correct values
        assert_eq!(
            parameters.get("uuid"),
            Some(&Parameter::String(uuid.to_string()))
        );
        assert_eq!(
            parameters.get("action_id"),
            Some(&Parameter::String(action_id))
        );
        assert_eq!(parameters.len(), 2);
    }

    /// Test round-trip conversion: ActionMeta -> parameters -> ActionMeta
    #[test]
    fn test_action_meta_round_trip() {
        let uuid = Uuid::new_v4();
        let action_id = "round_trip_test".to_string();

        let original_meta = ActionMeta {
            uuid,
            action_id: action_id.clone(),
        };

        // Convert to parameters and back
        let parameters = original_meta.to_parameters();
        let converted_meta = ActionMeta::from_parameters(&parameters);

        assert!(converted_meta.is_some());
        let converted_meta = converted_meta.unwrap();
        assert_eq!(converted_meta.uuid, uuid);
        assert_eq!(converted_meta.action_id, action_id);
    }

    /// Test concurrent action creation and resolution across threads
    #[tokio::test]
    async fn test_multi_thread_action() {
        let action_sync = Arc::new(ActionSync::<i32>::new());
        let id = Uuid::new_v4();

        // Consumer task creates request and waits for response in same thread
        let action_sync_wait = Arc::clone(&action_sync);
        let consumer = tokio::spawn(async move {
            let rx = action_sync_wait.create_request(id);
            action_sync_wait
                .wait_for_response(rx, id, Duration::from_secs(1))
                .await
        });

        // Producer task sends response after delay
        let action_sync_resolve = Arc::clone(&action_sync);
        let producer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            action_sync_resolve.resolve_request(id, 42)
        });

        let (wait_result, resolve_result) = tokio::join!(consumer, producer);

        assert_eq!(wait_result.unwrap().unwrap(), 42);
        assert!(resolve_result.unwrap().is_ok());
    }
}
