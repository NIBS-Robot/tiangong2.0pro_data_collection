use crate::rpc_proto;
use livekit::participant::RpcError as livekit_error;
use std::convert::TryFrom;
use thiserror::Error;

#[derive(Debug, Error, Clone, err_code::ErrorCode)]
pub enum ErrorCode {
    #[error("Unknown error")]
    #[error_code(2000)]
    UnknownError,

    #[error("Package version not sync")]
    #[error_code(2001)]
    VersionNotSync,

    #[error("RPC request ID not match")]
    #[error_code(2002)]
    ReqIdNotMatch,

    #[error("RPC request ID not found")]
    #[error_code(2003)]
    ReqIdNotFound,

    #[error("Method not found at destination")]
    #[error_code(2004)]
    MethodNotFound,

    #[error("Exception raised in method handler")]
    #[error_code(2005)]
    MethodException,

    #[error("RPC response timeout")]
    #[error_code(2006)]
    ResponseTimeout,

    #[error("RPC response canceled")]
    #[error_code(2007)]
    ResponseCanceled,

    #[error("Byte decode error")]
    #[error_code(2008)]
    ByteDecodeError,

    #[error("Byte stream error")]
    #[error_code(2009)]
    ByteStreamError,

    #[error("Serialization error")]
    #[error_code(2010)]
    SerializationError,

    #[error("Deserialization error")]
    #[error_code(2011)]
    DeserializationError,

    #[error("Execution order error")]
    #[error_code(2012)]
    ExecutionOrderError,
}

#[derive(Debug, Error, Clone)]
#[error(
    "ExtRpcError {{ code: {}, message: \"{}\", data: {:?} }}",
    code,
    message,
    data
)]
pub struct ExtRpcError {
    pub code: u32,
    pub message: String,
    pub data: Option<String>,
}

impl From<ExtRpcError> for livekit_error {
    fn from(ext_error: ExtRpcError) -> Self {
        livekit_error {
            code: ext_error.code,
            message: ext_error.message,
            data: ext_error.data,
        }
    }
}

impl ExtRpcError {
    pub fn new(code: ErrorCode, message: String, data: Option<String>) -> Self {
        Self {
            code: code.error_code(),
            message,
            data,
        }
    }

    pub fn _from_proto(proto: rpc_proto::Error) -> ExtRpcError {
        ExtRpcError {
            code: u32::try_from(proto.code).unwrap_or(ErrorCode::UnknownError.error_code()),
            message: proto.message,
            data: Some(proto.data),
        }
    }

    pub fn _to_proto(self) -> rpc_proto::Error {
        rpc_proto::Error {
            code: self.code as i32,
            message: self.message,
            data: if self.data.is_some() {
                self.data.unwrap()
            } else {
                "".to_string()
            },
        }
    }

    pub fn _from_livekit(err: livekit_error) -> ExtRpcError {
        ExtRpcError {
            code: err.code,
            message: err.message,
            data: err.data,
        }
    }

    pub fn _built_in(code: ErrorCode, data: Option<String>) -> ExtRpcError {
        ExtRpcError {
            code: code.error_code(),
            message: code.to_string(),
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_code_values() {
        assert_eq!(ErrorCode::UnknownError.error_code(), 2000);
        assert_eq!(ErrorCode::VersionNotSync.error_code(), 2001);
        assert_eq!(ErrorCode::ReqIdNotMatch.error_code(), 2002);
        assert_eq!(ErrorCode::ReqIdNotFound.error_code(), 2003);
        assert_eq!(ErrorCode::MethodNotFound.error_code(), 2004);
        assert_eq!(ErrorCode::MethodException.error_code(), 2005);
        assert_eq!(ErrorCode::ResponseTimeout.error_code(), 2006);
        assert_eq!(ErrorCode::ResponseCanceled.error_code(), 2007);
        assert_eq!(ErrorCode::ByteDecodeError.error_code(), 2008);
        assert_eq!(ErrorCode::ByteStreamError.error_code(), 2009);
        assert_eq!(ErrorCode::SerializationError.error_code(), 2010);
        assert_eq!(ErrorCode::DeserializationError.error_code(), 2011);
        assert_eq!(ErrorCode::ExecutionOrderError.error_code(), 2012);
    }

    #[test]
    fn test_error_code_display() {
        assert_eq!(ErrorCode::UnknownError.to_string(), "Unknown error");
        assert_eq!(
            ErrorCode::VersionNotSync.to_string(),
            "Package version not sync"
        );
        assert_eq!(
            ErrorCode::ReqIdNotMatch.to_string(),
            "RPC request ID not match"
        );
        assert_eq!(
            ErrorCode::MethodNotFound.to_string(),
            "Method not found at destination"
        );
        assert_eq!(ErrorCode::ByteDecodeError.to_string(), "Byte decode error");
    }

    #[test]
    fn test_ext_rpc_error_new() {
        let error = ExtRpcError::new(
            ErrorCode::MethodNotFound,
            "Custom message".to_string(),
            Some("Custom data".to_string()),
        );

        assert_eq!(error.code, 2004);
        assert_eq!(error.message, "Custom message");
        assert_eq!(error.data, Some("Custom data".to_string()));
    }

    #[test]
    fn test_ext_rpc_error_new_without_data() {
        let error = ExtRpcError::new(
            ErrorCode::ResponseTimeout,
            "Timeout occurred".to_string(),
            None,
        );

        assert_eq!(error.code, 2006);
        assert_eq!(error.message, "Timeout occurred");
        assert_eq!(error.data, None);
    }

    #[test]
    fn test_ext_rpc_error_built_in() {
        let error = ExtRpcError::_built_in(
            ErrorCode::ByteStreamError,
            Some("Stream failed".to_string()),
        );

        assert_eq!(error.code, 2009);
        assert_eq!(error.message, "Byte stream error");
        assert_eq!(error.data, Some("Stream failed".to_string()));
    }

    #[test]
    fn test_ext_rpc_error_built_in_without_data() {
        let error = ExtRpcError::_built_in(ErrorCode::SerializationError, None);

        assert_eq!(error.code, 2010);
        assert_eq!(error.message, "Serialization error");
        assert_eq!(error.data, None);
    }

    #[test]
    fn test_ext_rpc_error_to_proto() {
        let error = ExtRpcError {
            code: 2005,
            message: "Handler failed".to_string(),
            data: Some("Exception details".to_string()),
        };

        let proto = error._to_proto();

        assert_eq!(proto.code, 2005);
        assert_eq!(proto.message, "Handler failed");
        assert_eq!(proto.data, "Exception details");
    }

    #[test]
    fn test_ext_rpc_error_to_proto_without_data() {
        let error = ExtRpcError {
            code: 2001,
            message: "Version mismatch".to_string(),
            data: None,
        };

        let proto = error._to_proto();

        assert_eq!(proto.code, 2001);
        assert_eq!(proto.message, "Version mismatch");
        assert_eq!(proto.data, ""); // Empty string when data is None
    }

    #[test]
    fn test_ext_rpc_error_from_proto() {
        let proto = rpc_proto::Error {
            code: 2008,
            message: "Decode failed".to_string(),
            data: "Invalid bytes".to_string(),
        };

        let error = ExtRpcError::_from_proto(proto);

        assert_eq!(error.code, 2008);
        assert_eq!(error.message, "Decode failed");
        assert_eq!(error.data, Some("Invalid bytes".to_string()));
    }

    #[test]
    fn test_ext_rpc_error_from_proto_negative_code() {
        let proto = rpc_proto::Error {
            code: -1,
            message: "Negative code".to_string(),
            data: "Test".to_string(),
        };

        let error = ExtRpcError::_from_proto(proto);

        // Should fall back to UnknownError code when conversion fails
        assert_eq!(error.code, 2000);
        assert_eq!(error.message, "Negative code");
        assert_eq!(error.data, Some("Test".to_string()));
    }

    #[test]
    fn test_ext_rpc_error_from_livekit() {
        let livekit_err = livekit_error {
            code: 3000,
            message: "LiveKit error".to_string(),
            data: Some("LiveKit details".to_string()),
        };

        let error = ExtRpcError::_from_livekit(livekit_err);

        assert_eq!(error.code, 3000);
        assert_eq!(error.message, "LiveKit error");
        assert_eq!(error.data, Some("LiveKit details".to_string()));
    }

    #[test]
    fn test_ext_rpc_error_from_livekit_without_data() {
        let livekit_err = livekit_error {
            code: 3001,
            message: "Another LiveKit error".to_string(),
            data: None,
        };

        let error = ExtRpcError::_from_livekit(livekit_err);

        assert_eq!(error.code, 3001);
        assert_eq!(error.message, "Another LiveKit error");
        assert_eq!(error.data, None);
    }

    #[test]
    fn test_from_ext_rpc_error_to_livekit() {
        let ext_error = ExtRpcError {
            code: 2004,
            message: "Method not found".to_string(),
            data: Some("Method 'xyz' not available".to_string()),
        };

        let livekit_err: livekit_error = ext_error.into();

        assert_eq!(livekit_err.code, 2004);
        assert_eq!(livekit_err.message, "Method not found");
        assert_eq!(
            livekit_err.data,
            Some("Method 'xyz' not available".to_string())
        );
    }

    #[test]
    fn test_error_clone() {
        let error = ExtRpcError {
            code: 2003,
            message: "Request not found".to_string(),
            data: Some("ID: 12345".to_string()),
        };

        let cloned = error.clone();

        assert_eq!(error.code, cloned.code);
        assert_eq!(error.message, cloned.message);
        assert_eq!(error.data, cloned.data);
    }

    #[test]
    fn test_error_debug() {
        let error = ExtRpcError {
            code: 2006,
            message: "Timeout".to_string(),
            data: Some("5 seconds".to_string()),
        };

        let debug_str = format!("{:?}", error);
        assert!(debug_str.contains("2006"));
        assert!(debug_str.contains("Timeout"));
        assert!(debug_str.contains("5 seconds"));
    }

    #[test]
    fn test_error_display() {
        let error = ExtRpcError {
            code: 2007,
            message: "Canceled".to_string(),
            data: Some("User action".to_string()),
        };

        let display_str = format!("{}", error);
        assert!(display_str.contains("2007"));
        assert!(display_str.contains("Canceled"));
        assert!(display_str.contains("User action"));
    }
}
