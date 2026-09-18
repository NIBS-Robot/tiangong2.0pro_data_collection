"""Unit tests for ExtRpcService"""

import pytest
import asyncio
from livekit_ext_rpc.core import ExtRpcService
from livekit import rtc

pytestmark = pytest.mark.unit


class TestExtRpcServiceLifecycle:
    """Test service initialization and setup"""

    def test_service_initialization(self):
        """Test service initializes correctly"""
        service = ExtRpcService()

        assert service._room is None
        assert service._methods == {}
        assert service._pending_requests == {}
        assert service._handlers_registered is False

    def test_setup_room(self, mock_room):
        """Test room setup"""
        service = ExtRpcService()
        service.setup_room(mock_room)

        assert service._room == mock_room
        mock_room.on.assert_called_once_with(
            "connection_state_changed", service._on_state_changed
        )

    def test_handlers_registration_on_connect(self, mock_room, mock_logger):
        """Test handlers are registered when room connects"""
        service = ExtRpcService()
        service.setup_room(mock_room)

        # Simulate connection
        service._on_state_changed(rtc.ConnectionState.CONN_CONNECTED)

        assert service._handlers_registered is True
        mock_room.local_participant.register_rpc_method.assert_any_call(
            method_name="_rpc_handshake", handler=service._handle_rpc_handshake
        )
        mock_room.local_participant.register_rpc_method.assert_any_call(
            method_name="_rpc_process", handler=service._handle_rpc_process
        )
        mock_logger.info.assert_called_with("ExtRpcService Connected")

    @pytest.mark.asyncio
    async def test_cleanup_on_disconnect(self, mock_room, mock_logger):
        """Test cleanup when room disconnects"""

        service = ExtRpcService()
        service.setup_room(mock_room)

        # Add some pending state with proper asyncio.Future
        future = asyncio.Future()
        service._pending_requests["test_id"] = future
        service._pending_responses["test_id"] = "test_method"

        # Simulate disconnection
        service._on_state_changed(rtc.ConnectionState.CONN_DISCONNECTED)

        assert service._pending_requests == {}
        assert service._pending_responses == {}
        assert future.cancelled()
        mock_logger.info.assert_called_with("ExtRpcService Disconnected")


class TestExtRpcServiceMethods:
    """Test method registration and management"""

    def test_register_method(self, mock_logger):
        """Test method registration"""
        service = ExtRpcService()

        async def test_handler(data):
            return b"response"

        service.register_method("test.method", test_handler)

        assert "test.method" in service._methods
        assert service._methods["test.method"] == test_handler
        mock_logger.info.assert_called_with("Registered RPC method: test.method")

    def test_register_multiple_methods(self):
        """Test registering multiple methods"""
        service = ExtRpcService()

        async def handler1(data):
            return b"response1"

        async def handler2(data):
            return b"response2"

        service.register_method("method1", handler1)
        service.register_method("method2", handler2)

        assert len(service._methods) == 2
        assert "method1" in service._methods
        assert "method2" in service._methods

    def test_method_overwrite(self):
        """Test method registration overwrites existing"""
        service = ExtRpcService()

        async def handler1(data):
            return b"response1"

        async def handler2(data):
            return b"response2"

        service.register_method("test.method", handler1)
        service.register_method("test.method", handler2)

        assert service._methods["test.method"] == handler2
