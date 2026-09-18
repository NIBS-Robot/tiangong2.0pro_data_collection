"""Shared pytest fixtures for LiveKit ext RPC tests"""

import pytest
from unittest.mock import Mock
from livekit_ext_rpc.handler import ExtRpcInvocationData


@pytest.fixture
def sample_invocation_data():
    """Sample RPC invocation data"""
    return ExtRpcInvocationData(
        request_id="req_123",
        caller_identity="participant_001",
        payload=b"test_payload",
        timeout_ms=5000,
    )


@pytest.fixture
def empty_payload_data():
    """Invocation data with empty payload"""
    return ExtRpcInvocationData(
        request_id="req_empty",
        caller_identity="participant_002",
        payload=b"",
        timeout_ms=3000,
    )


@pytest.fixture
def large_payload_data():
    """Invocation data with large payload"""
    return ExtRpcInvocationData(
        request_id="req_large",
        caller_identity="participant_003",
        payload=b"x" * 15000,  # Larger than LIVEKIT_RPC_BYTE_LIMIT
        timeout_ms=10000,
    )


@pytest.fixture
def mock_room():
    """Mock LiveKit room for testing"""
    room = Mock()
    room.local_participant = Mock()
    room.local_participant.register_rpc_method = Mock()
    room.register_byte_stream_handler = Mock()
    return room


@pytest.fixture
def mock_logger(mocker):
    """Mock logger for testing"""
    return mocker.patch("livekit_ext_rpc.core.logger")
