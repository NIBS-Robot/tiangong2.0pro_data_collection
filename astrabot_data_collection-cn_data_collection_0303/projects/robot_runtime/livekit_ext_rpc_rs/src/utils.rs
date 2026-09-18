use crate::error::{ErrorCode, ExtRpcError};
use base64::{engine::general_purpose::STANDARD, Engine};
use prost::Message;
use std::result::Result;

pub fn decode_bytes(bytes: Vec<u8>) -> Result<String, ExtRpcError> {
    // Decodes bytes into a base64-encoded UTF-8 string.
    let base64_str = STANDARD.encode(bytes);
    String::from_utf8(base64_str.into_bytes())
        .map_err(|_| ExtRpcError::_built_in(ErrorCode::ByteDecodeError, None))
}

pub fn proto_to_str<T: Message>(msg: &T) -> Result<String, ExtRpcError> {
    // Serialize proto to base64-encoded string.
    let base64_str = STANDARD.encode(msg.encode_to_vec());
    String::from_utf8(base64_str.into_bytes())
        .map_err(|_| ExtRpcError::_built_in(ErrorCode::SerializationError, None))
}

pub fn str_to_proto<T: Message + Default>(s: String) -> Result<T, ExtRpcError> {
    // Deserialize base64-encoded string into a proto message.

    let bytes = STANDARD
        .decode(s.as_str())
        .map_err(|_| ExtRpcError::_built_in(ErrorCode::DeserializationError, None))?;

    T::decode(bytes.as_slice())
        .map_err(|_| ExtRpcError::_built_in(ErrorCode::DeserializationError, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn test_decode_bytes_success() {
        let bytes = b"Hello, world!".to_vec();
        let result = decode_bytes(bytes);
        assert!(result.is_ok());

        let decoded = result.unwrap();
        // The result should be base64 encoded, not the original string
        assert_eq!(decoded, "SGVsbG8sIHdvcmxkIQ==");
    }

    // Create a simple test protobuf message
    #[derive(Clone, PartialEq, Message)]
    struct TestMessage {
        #[prost(string, tag = "1")]
        message: String,
    }

    #[test]
    fn test_decode_bytes_empty() {
        let bytes = vec![];
        let result = decode_bytes(bytes);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "");
    }

    #[test]
    fn test_decode_bytes_ascii() {
        let bytes = b"Hello, World!".to_vec();
        let result = decode_bytes(bytes);
        assert!(result.is_ok());

        let encoded = result.unwrap();
        // Verify it's valid base64 by decoding it back
        let decoded_bytes = STANDARD.decode(&encoded).unwrap();
        assert_eq!(decoded_bytes, b"Hello, World!");
    }

    #[test]
    fn test_decode_bytes_binary() {
        let bytes = vec![0x00, 0x01, 0x02, 0xFF, 0xFE, 0xFD];
        let result = decode_bytes(bytes);
        assert!(result.is_ok());

        let encoded = result.unwrap();
        // Verify it's valid base64 by decoding it back
        let decoded_bytes = STANDARD.decode(&encoded).unwrap();
        assert_eq!(decoded_bytes, vec![0x00, 0x01, 0x02, 0xFF, 0xFE, 0xFD]);
    }

    #[test]
    fn test_proto_to_str_valid() {
        let msg = TestMessage {
            message: "test".to_string(),
        };
        let result = proto_to_str(&msg);
        assert!(result.is_ok());

        let encoded = result.unwrap();
        assert!(!encoded.is_empty());

        // Verify we can decode it back
        let decoded = str_to_proto::<TestMessage>(encoded).unwrap();
        assert_eq!(decoded.message, "test");
    }

    #[test]
    fn test_str_to_proto_valid() {
        let msg = TestMessage {
            message: "test".to_string(),
        };
        let encoded = proto_to_str(&msg).unwrap();
        let result = str_to_proto::<TestMessage>(encoded);
        assert!(result.is_ok());

        let decoded = result.unwrap();
        assert_eq!(decoded.message, "test");
    }

    #[test]
    fn test_str_to_proto_invalid_base64() {
        let result = str_to_proto::<TestMessage>("invalid-base64!@#".to_string());
        assert!(result.is_err());
    }

    #[test]
    fn test_str_to_proto_invalid_protobuf() {
        // Create invalid protobuf bytes
        let invalid_bytes = vec![0xFF, 0xFF, 0xFF];
        let invalid_base64 = STANDARD.encode(invalid_bytes);
        let result = str_to_proto::<TestMessage>(invalid_base64);
        assert!(result.is_err());
    }

    #[test]
    fn test_roundtrip() {
        let original = TestMessage {
            message: "Hello, Protobuf!".to_string(),
        };

        let encoded = proto_to_str(&original).unwrap();
        let decoded = str_to_proto::<TestMessage>(encoded).unwrap();

        assert_eq!(original, decoded);
    }
}
