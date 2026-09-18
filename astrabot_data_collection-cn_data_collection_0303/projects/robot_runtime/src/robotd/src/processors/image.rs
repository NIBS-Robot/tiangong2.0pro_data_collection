use anyhow::{Context, Result};
use dora_node_api::arrow::array::ArrayRef;
use dora_node_api::{
    arrow, arrow::array::UInt8Array, ArrowData, Metadata, MetadataParameters, Parameter,
};
use std::sync::Arc;

/// Decode Dora image data, convert to rgb, and return the data and dimensions
///
/// # Arguments
/// * `metadata` - The metadata of the image
/// * `data` - The data of the image of length width * height * 3
///
/// # Returns
/// * `Vec<u8>` - The rgb image data of length width * height * 3 (rgb)
/// * `u32` - The width of the image
/// * `u32` - The height of the image
pub fn decode_dora_image(metadata: &Metadata, data: ArrowData) -> Result<(Vec<u8>, u32, u32)> {
    let codec = if let Some(Parameter::String(data_type)) = metadata.parameters.get("data_type") {
        data_type.split("/").nth(1).unwrap_or("unknown")
    } else {
        "unknown"
    };

    let (height, width) = if let Some(Parameter::ListInt(shape)) = metadata.parameters.get("shape")
    {
        (shape[0] as u32, shape[1] as u32)
    } else {
        return Err(anyhow::anyhow!("No shape found in metadata"));
    };

    let data_size = width * height * 3;

    let raw_data: &[u8] = data
        .as_any()
        .downcast_ref::<UInt8Array>()
        .context("Failed to downcast to UInt8Array")?
        .values();

    // check length
    if raw_data.len() != data_size as usize {
        return Err(anyhow::anyhow!(
            "Image data size mismatch: expected {}, got {}",
            data_size,
            raw_data.len()
        ));
    }

    let rgb_data: Vec<u8> = match codec {
        "rgb8" => raw_data.to_vec(),
        "bgr8" => {
            let mut rgb_data = raw_data.to_vec();
            for pixel in rgb_data.chunks_exact_mut(3) {
                pixel.swap(0, 2); // Swaps B and R channels
            }
            rgb_data
        }
        _ => return Err(anyhow::anyhow!("Unsupported codec: {}", codec)),
    };

    Ok((rgb_data, width, height))
}

/// Process rgba image data, convert to rgb, and return arrow data and metadata
///
/// # Arguments
/// * `rgba_data` - The rgba image data
/// * `width` - The width of the image
/// * `height` - The height of the image
/// * `timestamp_us` - The timestamp of the image in microseconds
///
/// # Returns
/// * `Vec<u8>` - The rgb image data
/// * `MetadataParameters` - The metadata parameters
pub fn encode_dora_image_rgb_from_rgba(
    rgba_data: &[u8],
    width: usize,
    height: usize,
    timestamp_us: Option<u64>,
) -> Result<(ArrayRef, MetadataParameters)> {
    // data
    let expected_len = height * width * 4;
    if rgba_data.len() != expected_len {
        return Err(anyhow::anyhow!(
            "Invalid RGBA data length: expected {}, got {}",
            expected_len,
            rgba_data.len()
        ))
        .context("Failed to reshape rgba array");
    }

    // Create Arrow array directly from RGBA data without intermediate allocations
    let data = Arc::new(arrow::array::UInt8Array::from(
        rgba_data
            .chunks_exact(4)
            .flat_map(|pixel| &pixel[..3])
            .copied()
            .collect::<Vec<u8>>(),
    ));

    // meta
    let mut parameters = MetadataParameters::default();
    parameters.insert(
        "shape".to_string(),
        Parameter::ListInt(vec![height as i64, width as i64, 3]),
    );
    parameters.insert(
        "data_type".to_string(),
        Parameter::String("image/rgb8".to_string()),
    );
    parameters.insert(
        "encoding".to_string(),
        Parameter::String("rgb8".to_string()),
    );
    parameters.insert("width".to_string(), Parameter::Integer(width as i64));
    parameters.insert("height".to_string(), Parameter::Integer(height as i64));
    if let Some(timestamp_us) = timestamp_us {
        parameters.insert(
            "timestamp_us".to_string(),
            Parameter::String(timestamp_us.to_string()),
        );
    }
    Ok((data, parameters))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dora_message::metadata::ArrowTypeInfo;
    use dora_node_api::{
        arrow::datatypes::DataType,
        uhlc::{Timestamp, ID, NTP64},
        Metadata, Parameter,
    };
    use uuid::Uuid;

    fn create_test_video_frame(width: u32, height: u32) -> Vec<u8> {
        let mut image_data = vec![0u8; width as usize * height as usize * 4];
        for i in 0..image_data.len() {
            image_data[i] = (i % 255) as u8;
        }
        image_data
    }

    fn create_test_metadata() -> Metadata {
        let mut metadata = Metadata::new(
            Timestamp::new(NTP64::default(), ID::from(Uuid::new_v4())),
            ArrowTypeInfo {
                data_type: DataType::Utf8,
                len: 0,
                null_count: 0,
                validity: None,
                offset: 0,
                buffer_offsets: vec![],
                child_data: vec![],
            },
        );
        metadata.parameters.insert(
            "data_type".to_string(),
            Parameter::String("image/rgb8".to_string()),
        );
        metadata
            .parameters
            .insert("shape".to_string(), Parameter::ListInt(vec![480, 640, 3]));
        metadata
    }

    #[test]
    fn test_image_encoding_decoding() -> Result<()> {
        // Create test image data
        let width = 640;
        let height = 480;
        let rgba_data = create_test_video_frame(width, height);
        let timestamp_us = 1234567890;

        // Create test metadata
        let metadata = create_test_metadata();

        // Test encoding
        let (encoded_data, encoded_meta) = encode_dora_image_rgb_from_rgba(
            &rgba_data,
            width as usize,
            height as usize,
            Some(timestamp_us),
        )?;

        if let Some(Parameter::String(data_type)) = encoded_meta.get("data_type") {
            assert_eq!(data_type, "image/rgb8");
        } else {
            assert!(false);
        }
        assert_eq!(encoded_data.len(), width as usize * height as usize * 3);

        // Test decoding
        let (decoded_data, decoded_width, decoded_height) =
            decode_dora_image(&metadata, ArrowData::from(encoded_data))?;

        assert_eq!(decoded_width, width);
        assert_eq!(decoded_height, height);
        assert_eq!(decoded_data.len(), width as usize * height as usize * 3);

        Ok(())
    }

    #[test]
    fn test_invalid_image_data() {
        // Test with invalid dimensions
        let result = encode_dora_image_rgb_from_rgba(&[], 1, 1, Some(1234567890));
        assert!(result.is_err());

        // Test with mismatched dimensions
        let result = encode_dora_image_rgb_from_rgba(&[0; 100], 10, 10, Some(1234567890));
        println!("result: {:?}", result);
        assert!(result.is_err());
    }
}
