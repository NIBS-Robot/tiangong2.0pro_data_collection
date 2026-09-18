"""Unit tests for RPC handler functionality"""

import pytest
from livekit_ext_rpc.handler import (
    large_payload,
    LIVEKIT_RPC_BYTE_LIMIT,
)

pytestmark = pytest.mark.unit


class TestExtRpcInvocationData:
    """Test ExtRpcInvocationData dataclass"""

    def test_invocation_data_creation(self, sample_invocation_data):
        """Test creating invocation data"""
        data = sample_invocation_data

        assert data.request_id == "req_123"
        assert data.caller_identity == "participant_001"
        assert data.payload == b"test_payload"
        assert data.timeout_ms == 5000

    def test_large_payload_exceeds_limit(self, large_payload_data):
        """Test large payload exceeds byte limit"""
        assert len(large_payload_data.payload) > LIVEKIT_RPC_BYTE_LIMIT


class TestLargePayloadDecorator:
    """Test large_payload decorator"""

    def test_large_payload_decorator_marks_function(self):
        """Test decorator adds expected attribute"""

        @large_payload
        def test_handler(data):
            return b"response"

        assert test_handler._expect_large_payload is True

    def test_function_without_decorator(self):
        """Test function without decorator has no attribute"""

        def normal_handler(data):
            return b"response"

        assert not hasattr(normal_handler, "_expect_large_payload")
