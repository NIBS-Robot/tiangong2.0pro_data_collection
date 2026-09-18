import base64
from typing import Type, TypeVar
from google.protobuf.message import Message

from livekit_ext_rpc.error import ExtRpcError

T = TypeVar("T", bound=Message)


def decode_bytes(b: bytes) -> str:
    """Decodes bytes into a base64-encoded UTF-8 string."""
    try:
        return base64.b64encode(b).decode("utf-8")
    except Exception:
        raise ExtRpcError._built_in(ExtRpcError.ErrorCode.BYTE_DECODE_ERROR)


def proto_to_str(msg: Message) -> str:
    """Serialize proto to base64-encoded string."""
    try:
        return base64.b64encode(msg.SerializeToString()).decode("utf-8")
    except Exception:
        raise ExtRpcError._built_in(ExtRpcError.ErrorCode.SERIALIZATION_ERROR)


def str_to_proto(s: str, msg_type: Type[T]) -> T:
    """Deserialize base64-encoded string into a proto message."""
    try:
        msg = msg_type()
        msg.ParseFromString(base64.b64decode(s))
        return msg
    except Exception:
        raise ExtRpcError._built_in(ExtRpcError.ErrorCode.DESERIALIZATION_ERROR)
