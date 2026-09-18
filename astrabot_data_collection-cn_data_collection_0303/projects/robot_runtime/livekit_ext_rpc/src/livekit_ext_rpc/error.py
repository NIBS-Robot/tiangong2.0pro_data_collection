from enum import IntEnum
from typing import ClassVar, Dict, Union, Optional
from livekit.rtc import RpcError as livekit_error
import livekit_ext_rpc.livekit_ext_rpc_pb2 as rpc_proto


class ExtRpcError(Exception):
    class ErrorCode(IntEnum):
        UNKNOWN_ERROR = 2000
        VERSION_NOT_SYNC = 2001
        REQ_ID_NOT_MATCH = 2002
        REQ_ID_NOT_FOUND = 2003
        METHOD_NOT_FOUND = 2004
        METHOD_EXCEPTION = 2005
        RESPONSE_TIMEOUT = 2006
        RESPONSE_CANCELED = 2007
        BYTE_DECODE_ERROR = 2008
        BYTE_STREAM_ERROR = 2009
        SERIALIZATION_ERROR = 2010
        DESERIALIZATION_ERROR = 2011
        EXECUTION_ORDER_ERROR = 2012

    ErrorMessage: ClassVar[Dict[ErrorCode, str]] = {
        ErrorCode.UNKNOWN_ERROR: "Unknown error",
        ErrorCode.VERSION_NOT_SYNC: "Package version not sync",
        ErrorCode.REQ_ID_NOT_MATCH: "RPC request ID not match",
        ErrorCode.REQ_ID_NOT_FOUND: "RPC request ID not found",
        ErrorCode.METHOD_NOT_FOUND: "Method not found at destination",
        ErrorCode.METHOD_EXCEPTION: "Exception raised in method handler",
        ErrorCode.RESPONSE_TIMEOUT: "RPC response timeout",
        ErrorCode.RESPONSE_CANCELED: "RPC response canceled",
        ErrorCode.BYTE_DECODE_ERROR: "Byte decode error",
        ErrorCode.BYTE_STREAM_ERROR: "Byte stream error",
        ErrorCode.SERIALIZATION_ERROR: "Serialization error",
        ErrorCode.DESERIALIZATION_ERROR: "Deserialization error",
        ErrorCode.EXECUTION_ORDER_ERROR: "Execution order error",
    }

    def __init__(
        self,
        code: Union[int, "ExtRpcError.ErrorCode"],
        message: str,
        data: Optional[str] = None,
    ):
        """
        Creates an error object with the given code and message, plus an optional data payload
        If thrown in an RPC method handler, the error will be sent back to the caller
        """
        super().__init__(message)
        self._code = code
        self._message = message
        self._data = data

    @property
    def code(self) -> int:
        """Error code value"""
        return self._code

    @property
    def message(self) -> str:
        """A readable error message"""
        return self._message

    @property
    def data(self) -> Optional[str]:
        """Optional additional data associated with the error"""
        return self._data

    @classmethod
    def _from_proto(cls, proto: rpc_proto.Error) -> "ExtRpcError":
        return cls(proto.code, proto.message, proto.data)

    def _to_proto(self) -> rpc_proto.Error:
        return rpc_proto.Error(code=self.code, message=self.message, data=self.data)

    @classmethod
    def _from_livekit(cls, err: livekit_error) -> "ExtRpcError":
        return cls(err.code, err.message, err.data)

    @classmethod
    def _built_in(
        cls, code: "ExtRpcError.ErrorCode", data: Optional[str] = None
    ) -> "ExtRpcError":
        message = cls.ErrorMessage[code]
        return cls(code, message, data)
