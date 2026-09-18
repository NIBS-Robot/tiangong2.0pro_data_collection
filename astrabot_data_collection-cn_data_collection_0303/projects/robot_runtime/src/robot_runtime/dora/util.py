from typing import Any
import pyarrow as pa
from robot_runtime.dora.io import DataType


def encode_data(data: Any, data_type: DataType) -> pa.Array:
    """Encode data to a pyarrow array.

    Args:
        data: The data to encode.
        data_type: The type of the data.

    Returns:
        The encoded data as a pyarrow array.
    """
    if data is None:
        return pa.array([])

    match data_type:
        case DataType.RAW:
            return data
        case DataType.SCALAR:
            return pa.array([data])
        case DataType.ARRAY:
            return pa.array(data)
        case DataType.DICT:
            return pa.array([data])
        case DataType.IMAGE:
            # TODO: handle image
            return pa.array(data)
        case DataType.TIMER:
            # NOTE: timer don't have data
            raise ValueError("Timer type should not have data field")
        case _:
            raise ValueError(f"Unknown data type: {data_type}")


def decode_data(data: pa.Array, data_type: DataType) -> Any:
    """Decode data from a pyarrow array.

    Args:
        data: The data to decode.
        data_type: The type of the data.

    Returns:
        The decoded data.
    """
    match data_type:
        case DataType.RAW:
            return data
        case DataType.SCALAR:
            return data.to_numpy(zero_copy_only=False).item()
        case DataType.ARRAY:
            return data.to_numpy(zero_copy_only=False)
        case DataType.DICT:
            return data.to_numpy(zero_copy_only=False).item()
        case DataType.IMAGE:
            # TODO: handle image
            return data
        case DataType.TIMER:
            # NOTE: timer don't have data
            return ""
        case _:
            raise ValueError(f"Unknown data type: {data_type}")
