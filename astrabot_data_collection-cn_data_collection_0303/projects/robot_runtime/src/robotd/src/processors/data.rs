use anyhow::{Context, Result};
use base64::prelude::*;
use dora_message::uhlc::{self, NTP64};
use dora_node_api::{
    arrow::{
        array::{ArrayRef, RecordBatch},
        datatypes::{Field, Schema},
        ipc::{reader::StreamReader, writer::StreamWriter},
    },
    ArrowData,
};
use std::sync::Arc;

/// Serialize a Dora data object to a base64 encoded string
///
/// # Arguments
/// * `data` - The Dora data object to serialize
/// * `timestamp` - The timestamp of the data
///
/// # Returns
/// A base64 encoded byte vector
pub fn serialize_dora_data(data: ArrowData, timestamp: &uhlc::Timestamp) -> Result<Vec<u8>> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "data",
        data.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![ArrayRef::from(data)])
        .context("Failed to create record batch")?;
    // Create buffer with timestamp prefix
    let timestamp_bytes = timestamp.get_time().as_u64().to_le_bytes();
    let mut buffer_with_timestamp = Vec::with_capacity(timestamp_bytes.len() + 1024); // Reserve space for timestamp + estimated Arrow data
    buffer_with_timestamp.extend_from_slice(&timestamp_bytes); // 8 bytes for length

    // Write Arrow data directly to the buffer after timestamp
    // NOTE: stream writer will append the Arrow data to the buffer
    {
        let mut stream_writer =
            StreamWriter::try_new(&mut buffer_with_timestamp, batch.schema_ref())
                .context("Failed to create stream writer")?;
        stream_writer
            .write(&batch)
            .context("Failed to write record batch")?;
        stream_writer
            .finish()
            .context("Failed to finish stream writer")?;
    }
    let payload: Vec<u8> = BASE64_STANDARD.encode(buffer_with_timestamp).into_bytes();
    Ok(payload)
}

/// Deserialize a base64 encoded string to a Dora data object
///
/// # Arguments
/// * `payload` - The base64 encoded string to deserialize
///
/// # Returns
/// A Dora data object, and the timestamp as a NTP64
pub fn deserialize_dora_data(payload: &[u8]) -> Result<(ArrayRef, Option<NTP64>)> {
    // Decode base64 string to bytes
    let decoded = BASE64_STANDARD
        .decode(payload)
        .context("Failed to decode base64 payload")?;

    // Find the timestamp in the decoded bytes
    // Extract the timestamp length from the first 8 bytes
    let timestamp = NTP64(u64::from_le_bytes(
        decoded[0..8]
            .try_into()
            .context("Failed to read timestamp length")?,
    ));

    // The Arrow data starts after the timestamp
    let arrow_data_start = 8;
    let arrow_data = &decoded[arrow_data_start..];

    // Create a stream reader from the decoded bytes
    let cursor = std::io::Cursor::new(arrow_data);
    let mut reader =
        StreamReader::try_new(cursor, None).context("Failed to create stream reader")?;

    // Read the record batch
    let batch = reader
        .next()
        .context("Failed to read record batch")?
        .context("No record batch found")?;

    // Extract the data array from the record batch
    let array = batch
        .column_by_name("data")
        .context("Failed to find 'data' column in record batch")?
        .clone();

    // Convert to ArrowData
    Ok((array, Some(timestamp)))
}

// #[cfg(test)]
// mod tests {
//     use super::*;
//     use dora_node_api::arrow::array::UInt8Array;

//     #[test]
//     fn test_data_serialization_deserialization() -> Result<()> {
//         // Create test data
//         let test_data = b"test data";
//         let arrow_data = ArrowData::from(UInt8Array::from(test_data.to_vec()));

//         // Test serialization
//         let serialized = serialize_dora_data(arrow_data.clone())?;
//         assert!(!serialized.is_empty());

//         // Test deserialization
//         let deserialized = deserialize_dora_data(serialized.as_bytes())?;
//         let deserialized_data = deserialized
//             .as_any()
//             .downcast_ref::<UInt8Array>()
//             .context("Failed to downcast to UInt8Array")?
//             .values();

//         assert_eq!(deserialized_data, test_data);

//         Ok(())
//     }

//     #[test]
//     fn test_invalid_data_serialization() {
//         // Test with empty data
//         let result = serialize_dora_data(ArrowData::from(UInt8Array::from(vec![])));
//         assert!(result.is_err());

//         // Test with invalid deserialization
//         let result = deserialize_dora_data(b"invalid base64");
//         assert!(result.is_err());
//     }
// }
