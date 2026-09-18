"""Unit tests for service_manager.py"""

import pytest
import asyncio

from robot_runtime.ros2.service_manager import ServiceManager
from robot_runtime.ros2.config_schema import ServiceConfig

pytestmark = pytest.mark.unit


class TestServiceManagerLifecycle:
    """Test initialization, configuration, and shutdown"""

    def test_initialization_with_configs(self, sample_service_config):
        """Test ServiceManager initializes correctly"""
        service_configs = {"test_service": sample_service_config}
        manager = ServiceManager(service_configs)

        assert manager.service_configs == service_configs
        assert manager.service_clients == {}
        assert manager.callback_group is not None

    def test_initialization_empty(self):
        """Test ServiceManager with no services"""
        manager = ServiceManager({})

        assert manager.service_configs == {}
        assert manager.service_clients == {}
        assert manager.callback_group is not None

    def test_shutdown_empty_manager(self):
        """Test shutdown with no clients"""
        manager = ServiceManager({})
        manager.shutdown()  # Should not raise

        assert manager.service_clients == {}

    def test_shutdown_with_client_errors(
        self, mock_logger, sample_service_config, mocker
    ):
        """Test shutdown handles external client destruction errors"""
        mock_logger_instance = mock_logger("service_manager")
        # Mock client that fails to destroy properly
        mock_client = mocker.Mock()
        mock_client.destroy.side_effect = Exception("Failed to destroy client")

        manager = ServiceManager({"test_service": sample_service_config})
        manager.service_clients = {"test_service": mock_client}

        # Should handle external cleanup errors gracefully
        manager.shutdown()

        # State should still be cleaned up despite external errors
        assert manager.service_clients == {}
        # Verify error was logged
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Error destroying service client" in error_call
        assert "test_service" in error_call

    def test_multiple_service_configuration(
        self, mock_node, mock_import_module, mocker
    ):
        """Test managing multiple services correctly"""
        config1 = ServiceConfig(
            type="example_interfaces/srv/AddTwoInts",
            name="/service1",
        )
        config2 = ServiceConfig(
            type="example_interfaces/srv/AddTwoInts",
            name="/service2",
        )

        configs = {"svc1": config1, "svc2": config2}
        manager = ServiceManager(configs)

        mock_client1 = mocker.Mock()
        mock_client2 = mocker.Mock()
        mock_node.create_client.side_effect = [mock_client1, mock_client2]
        mock_import_module.return_value = mocker.Mock()

        manager.initialize_clients(mock_node)

        # Should manage both services
        assert len(manager.service_clients) == 2
        assert "svc1" in manager.service_clients
        assert "svc2" in manager.service_clients


class TestServiceManagerCalling:
    """Test making service calls and handling responses"""

    @pytest.mark.asyncio
    async def test_call_unconfigured_service(self):
        """Test calling service that doesn't exist"""
        manager = ServiceManager({})

        with pytest.raises(ValueError, match="Service method 'unknown' not available"):
            await manager.call_service("unknown", None)

    @pytest.mark.asyncio
    async def test_successful_service_call_flow(self, mocker, sample_service_config):
        """Test complete successful service call flow"""
        # Mock successful external service
        mock_client = mocker.Mock()
        mock_response = mocker.Mock()
        successful_future = asyncio.Future()
        successful_future.set_result(mock_response)
        mock_client.call_async.return_value = successful_future

        manager = ServiceManager({"test_service": sample_service_config})
        manager.service_clients["test_service"] = mock_client

        request_msg = mocker.Mock()
        result = await manager.call_service("test_service", request_msg)

        # Verify request passed through, response returned
        mock_client.call_async.assert_called_once_with(request_msg)
        assert result == mock_response

    def test_wait_for_server_configuration(self, mock_node, mock_import_module, mocker):
        """Test wait_for_server configuration behavior"""
        # Test with wait_for_server disabled
        config = ServiceConfig(
            type="example_interfaces/srv/AddTwoInts",
            name="/test_service",
            wait_for_server=False,  # Key configuration: don't wait
        )

        mock_client = mocker.Mock()
        mock_node.create_client.return_value = mock_client
        mock_import_module.return_value = mocker.Mock()

        manager = ServiceManager({"test_service": config})
        manager.initialize_clients(mock_node)

        # Should not call wait_for_service when disabled
        mock_client.wait_for_service.assert_not_called()

        # Test with wait_for_server enabled (default)
        config_with_wait = ServiceConfig(
            type="example_interfaces/srv/AddTwoInts",
            name="/test_service2",
            wait_for_server=True,
        )

        mock_client2 = mocker.Mock()
        mock_client2.wait_for_service.return_value = True
        mock_node.create_client.return_value = mock_client2
        mock_import_module.return_value = mocker.Mock()

        manager2 = ServiceManager({"test_service2": config_with_wait})
        manager2.initialize_clients(mock_node)

        # Should call wait_for_service when enabled
        mock_client2.wait_for_service.assert_called_once()


class TestServiceManagerErrorHandling:
    """Test timeout, failures, and error scenarios"""

    def test_client_creation_failure(
        self, mock_node, mock_logger, mock_import_module, sample_service_config, mocker
    ):
        """Test handling when ROS client creation fails"""
        mock_logger_instance = mock_logger("service_manager")
        # Mock the external ROS boundary
        mock_node.create_client.side_effect = Exception("ROS node unavailable")
        mock_import_module.return_value = mocker.Mock()

        service_configs = {"test_service": sample_service_config}
        manager = ServiceManager(service_configs)

        # This should handle the external failure gracefully
        manager.initialize_clients(mock_node)

        # Verify failed client is not added to service_clients
        assert "test_service" not in manager.service_clients
        # Verify error was logged
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Failed to create service client" in error_call
        assert sample_service_config.name in error_call

    def test_server_not_available(
        self, mock_node, sample_service_config, mock_import_module, mocker
    ):
        """Test handling when service server is not running"""
        # Mock external ROS system behavior
        mock_client = mocker.Mock()
        mock_client.wait_for_service.return_value = False  # Server not available
        mock_node.create_client.return_value = mock_client
        mock_import_module.return_value = mocker.Mock()

        service_configs = {"test_service": sample_service_config}
        manager = ServiceManager(service_configs)

        manager.initialize_clients(mock_node)

        # Client should still be registered even if server not available
        assert "test_service" in manager.service_clients

    @pytest.mark.asyncio
    async def test_service_call_timeout(self, mocker, fast_service_config):
        """Test service call timeout handling"""
        # Mock external slow service
        mock_client = mocker.Mock()
        slow_future = asyncio.Future()  # Never completes
        mock_client.call_async.return_value = slow_future

        manager = ServiceManager({"fast_service": fast_service_config})
        manager.service_clients["fast_service"] = mock_client

        # Should timeout due to external service being slow
        with pytest.raises(asyncio.TimeoutError) as exc_info:
            await manager.call_service("fast_service", None)

        # Verify timeout error mentions the service and timeout value
        error_msg = str(exc_info.value)
        assert fast_service_config.name in error_msg
        assert str(fast_service_config.process_timeout) in error_msg

    @pytest.mark.asyncio
    async def test_service_call_external_failure(self, mocker, sample_service_config):
        """Test handling when external service call fails"""
        # Mock external service failure
        mock_client = mocker.Mock()
        failed_future = asyncio.Future()
        failed_future.set_exception(Exception("Service unavailable"))
        mock_client.call_async.return_value = failed_future

        manager = ServiceManager({"test_service": sample_service_config})
        manager.service_clients["test_service"] = mock_client

        # Should propagate external service errors
        with pytest.raises(
            RuntimeError, match="Service call to '/add_two_ints' failed"
        ):
            await manager.call_service("test_service", None)
