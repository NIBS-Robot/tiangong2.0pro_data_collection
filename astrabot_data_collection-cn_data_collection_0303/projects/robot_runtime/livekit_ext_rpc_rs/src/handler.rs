use crate::error::ExtRpcError;
use derivative::Derivative;
use std::future::Future;
use std::pin::Pin;
use std::result::Result;
use std::sync::Arc;

// Setting tailscale mtu to 1400 fixes the bytestream timeout problem
pub const LIVEKIT_RPC_BYTE_LIMIT: u32 = 10 * 1024;
pub const DEFAULT_TIMEOUT_DURATION: u32 = 10000;

pub struct ExtRpcInvocationData {
    // Data passed to method handler for incoming RPC invocations
    // Attributes:
    //     request_id (str): The unique request ID
    //     caller_identity (str): The unique participant identity of the caller
    //     payload (bytes): The payload of the request
    //     timeout_ms (int): The maximum time the caller will wait for a response
    pub request_id: String,
    pub caller_identity: String,
    pub payload: Vec<u8>,
    pub timeout_ms: u32,
}

pub type ExtRpcHandler = Arc<
    dyn Fn(
            ExtRpcInvocationData,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>>
        + Send
        + Sync,
>;

#[derive(Derivative, Clone)]
#[derivative(Debug)]
pub struct ExtRpcHandlerInfo {
    #[derivative(Debug = "ignore")]
    pub handler: ExtRpcHandler,
    pub expect_large_payload: bool,
}

impl ExtRpcHandlerInfo {
    pub fn new(handler: ExtRpcHandler, expect_large_payload: bool) -> Self {
        Self {
            handler,
            expect_large_payload,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::task::{Context, Poll};
    use tokio::runtime::Runtime;

    // Mock future for testing
    struct MockFuture {
        result: Result<Option<Vec<u8>>, ExtRpcError>,
        polled: Arc<Mutex<bool>>,
    }

    impl Future for MockFuture {
        type Output = Result<Option<Vec<u8>>, ExtRpcError>;

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut polled = self.polled.lock().unwrap();
            if *polled {
                Poll::Ready(self.result.clone())
            } else {
                *polled = true;
                Poll::Pending
            }
        }
    }

    // Test handler function
    async fn test_handler(data: ExtRpcInvocationData) -> Result<Option<Vec<u8>>, ExtRpcError> {
        // Echo back the payload with some modification
        let response = format!(
            "Echo: {} from {}",
            String::from_utf8_lossy(&data.payload),
            data.caller_identity
        );
        Ok(Some(response.into_bytes()))
    }

    // Test handler that returns None
    async fn test_handler_none(
        _data: ExtRpcInvocationData,
    ) -> Result<Option<Vec<u8>>, ExtRpcError> {
        Ok(None)
    }

    // Test handler that returns an error
    async fn test_handler_error(
        _data: ExtRpcInvocationData,
    ) -> Result<Option<Vec<u8>>, ExtRpcError> {
        Err(ExtRpcError::new(
            crate::error::ErrorCode::MethodException,
            "Test error".to_string(),
            Some("Test error data".to_string()),
        ))
    }

    #[test]
    fn test_constants() {
        assert_eq!(LIVEKIT_RPC_BYTE_LIMIT, 10 * 1024);
        assert_eq!(DEFAULT_TIMEOUT_DURATION, 10000);
    }

    #[test]
    fn test_ext_rpc_invocation_data_creation() {
        let data = ExtRpcInvocationData {
            request_id: "req_123".to_string(),
            caller_identity: "alice".to_string(),
            payload: b"Hello, World!".to_vec(),
            timeout_ms: 5000,
        };

        assert_eq!(data.request_id, "req_123");
        assert_eq!(data.caller_identity, "alice");
        assert_eq!(data.payload, b"Hello, World!");
        assert_eq!(data.timeout_ms, 5000);
    }

    #[test]
    fn test_ext_rpc_invocation_data_empty_payload() {
        let data = ExtRpcInvocationData {
            request_id: "req_456".to_string(),
            caller_identity: "bob".to_string(),
            payload: vec![],
            timeout_ms: 10000,
        };

        assert_eq!(data.request_id, "req_456");
        assert_eq!(data.caller_identity, "bob");
        assert!(data.payload.is_empty());
        assert_eq!(data.timeout_ms, 10000);
    }

    #[test]
    fn test_ext_rpc_handler_info_new() {
        let handler: ExtRpcHandler =
            Arc::new(|_data| Box::pin(async { Ok(b"test response".to_vec()) }));

        let info = ExtRpcHandlerInfo::new(handler, false);

        assert!(!info.expect_large_payload);
    }

    #[test]
    fn test_ext_rpc_handler_info_clone() {
        let handler: ExtRpcHandler =
            Arc::new(|_data| Box::pin(async { Ok(b"test response".to_vec()) }));

        let info = ExtRpcHandlerInfo::new(handler, false);
        let cloned = info.clone();

        assert_eq!(info.expect_large_payload, cloned.expect_large_payload);
    }

    #[test]
    fn test_handler_execution() {
        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let data = ExtRpcInvocationData {
                request_id: "test_req".to_string(),
                caller_identity: "test_user".to_string(),
                payload: b"Hello".to_vec(),
                timeout_ms: 1000,
            };

            let result = test_handler(data).await;
            assert!(result.is_ok());

            let response = result.unwrap();
            assert!(response.is_some());

            let response_bytes = response.unwrap();
            let response_str = String::from_utf8(response_bytes).unwrap();
            assert_eq!(response_str, "Echo: Hello from test_user");
        });
    }

    #[test]
    fn test_handler_none_response() {
        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let data = ExtRpcInvocationData {
                request_id: "test_req_none".to_string(),
                caller_identity: "test_user".to_string(),
                payload: b"Test".to_vec(),
                timeout_ms: 1000,
            };

            let result = test_handler_none(data).await;
            assert!(result.is_ok());

            let response = result.unwrap();
            assert!(response.is_none());
        });
    }

    #[test]
    fn test_handler_error_response() {
        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let data = ExtRpcInvocationData {
                request_id: "test_req_error".to_string(),
                caller_identity: "test_user".to_string(),
                payload: b"Test".to_vec(),
                timeout_ms: 1000,
            };

            let result = test_handler_error(data).await;
            assert!(result.is_err());

            let error = result.unwrap_err();
            assert_eq!(
                error.code,
                crate::error::ErrorCode::MethodException.error_code()
            );
            assert_eq!(error.message, "Test error");
            assert_eq!(error.data, Some("Test error data".to_string()));
        });
    }

    #[test]
    fn test_handler_with_large_payload() {
        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let large_payload_data = vec![0u8; 5000]; // 5KB payload

            let data = ExtRpcInvocationData {
                request_id: "large_req".to_string(),
                caller_identity: "large_user".to_string(),
                payload: large_payload_data.clone(),
                timeout_ms: 10000,
            };

            let result = test_handler(data).await;
            assert!(result.is_ok());

            let response = result.unwrap();
            assert!(response.is_some());

            let response_bytes = response.unwrap();
            let response_str = String::from_utf8(response_bytes).unwrap();
            assert!(response_str.contains("large_user"));
        });
    }

    #[test]
    fn test_handler_timeout_handling() {
        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let data = ExtRpcInvocationData {
                request_id: "timeout_req".to_string(),
                caller_identity: "timeout_user".to_string(),
                payload: b"Timeout test".to_vec(),
                timeout_ms: 0, // Very short timeout
            };

            let result = test_handler(data).await;
            assert!(result.is_ok()); // Handler should still complete successfully
        });
    }

    #[test]
    fn test_ext_rpc_handler_type_compatibility() {
        // Test that our handler type is compatible with async functions
        let handler: ExtRpcHandler = Arc::new(|data| {
            Box::pin(async move {
                let response = format!("Processed: {}", data.request_id);
                Ok(response.into_bytes())
            })
        });

        let rt = Runtime::new().unwrap();

        rt.block_on(async {
            let data = ExtRpcInvocationData {
                request_id: "compat_test".to_string(),
                caller_identity: "compat_user".to_string(),
                payload: b"Test".to_vec(),
                timeout_ms: 1000,
            };

            let result = handler(data).await;
            assert!(result.is_ok());

            let response = result.unwrap();

            let response_str = String::from_utf8(response).unwrap();
            assert_eq!(response_str, "Processed: compat_test");
        });
    }

    #[test]
    fn test_handler_info_debug() {
        let handler: ExtRpcHandler =
            Arc::new(|_data| Box::pin(async { Ok(b"debug test".to_vec()) }));

        let info = ExtRpcHandlerInfo::new(handler, true);
        let debug_str = format!("{:?}", info);

        assert!(debug_str.contains("ExtRpcHandlerInfo"));
        assert!(debug_str.contains("expect_large_payload"));
    }
}
