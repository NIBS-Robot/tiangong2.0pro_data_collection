"""Unit tests for RPC utils"""

import pytest
import base64
from livekit_ext_rpc.utils import decode_bytes, proto_to_str, str_to_proto
from livekit_ext_rpc.error import ExtRpcError

pytestmark = pytest.mark.unit


class TestUtilsFunctions:
    """Test utility functions"""

    def test_decode_bytes_success(self):
        """Test successful bytes decoding"""
        test_bytes = b"hello world"
        result = decode_bytes(test_bytes)

        expected = base64.b64encode(test_bytes).decode("utf-8")
        assert result == expected

    def test_proto_serialization_error(self):
        """Test proto serialization error handling"""

        # Mock proto message that fails to serialize
        class BadProto:
            def SerializeToString(self):
                raise Exception("Serialization failed")

        bad_msg = BadProto()

        with pytest.raises(ExtRpcError) as exc_info:
            proto_to_str(bad_msg)

        assert exc_info.value.code == ExtRpcError.ErrorCode.SERIALIZATION_ERROR

    def test_proto_deserialization_error(self):
        """Test proto deserialization error handling"""

        # Mock proto class that fails to parse
        class BadProtoClass:
            def ParseFromString(self, data):
                raise Exception("Parse failed")

        with pytest.raises(ExtRpcError) as exc_info:
            str_to_proto("invalid_base64", BadProtoClass)

        assert exc_info.value.code == ExtRpcError.ErrorCode.DESERIALIZATION_ERROR
