"""Unit tests for action_manager.py"""

import pytest
import asyncio
import threading

from robot_runtime.ros2.action_manager import ActionManager
from robot_runtime.ros2.config_schema import ActionConfig

pytestmark = pytest.mark.unit


class TestActionManagerLifecycle:
    """Test initialization, configuration, and shutdown"""

    def test_action_manager_initialization(self, sample_action_config):
        """Test ActionManager initializes correctly"""
        action_configs = {"test_action": sample_action_config}
        manager = ActionManager(action_configs)

        assert manager.action_configs == action_configs
        assert manager.action_clients == {}
        assert manager.callback_group is not None
        assert manager.goal_handles == {}
        assert isinstance(manager.goal_lock, type(threading.Lock()))

    def test_empty_initialization(self):
        """Test ActionManager with no actions"""
        manager = ActionManager({})

        assert manager.action_configs == {}
        assert manager.action_clients == {}
        assert manager.callback_group is not None
        assert manager.goal_handles == {}

    def test_shutdown_empty_manager(self):
        """Test shutdown with no clients"""
        manager = ActionManager({})
        manager.shutdown()  # Should not raise

        assert manager.action_clients == {}
        assert manager.goal_handles == {}

    def test_initialize_clients_success(
        self,
        mock_node,
        mock_action_client,
        mock_import_module,
        sample_action_config,
        mocker,
    ):
        """Test successful initialization of action clients"""
        mock_client = mocker.Mock()
        mock_client.wait_for_server.return_value = True
        mock_action_client.return_value = mock_client
        mock_import_module.return_value = mocker.Mock()

        action_configs = {"test_action": sample_action_config}
        manager = ActionManager(action_configs)

        manager.initialize_clients(mock_node)

        mock_action_client.assert_called_once()
        assert "test_action" in manager.action_clients
        assert manager.action_clients["test_action"] == mock_client

    def test_shutdown_with_client_errors(
        self, mock_logger, sample_action_config, mocker
    ):
        """Test shutdown handles external client destruction errors"""
        mock_logger_instance = mock_logger("action_manager")
        # Mock client that fails to destroy properly
        mock_client = mocker.Mock()
        mock_client.destroy.side_effect = Exception("Failed to destroy client")

        manager = ActionManager({"test_action": sample_action_config})
        manager.action_clients = {"test_action": mock_client}

        # Should handle external cleanup errors gracefully
        manager.shutdown()

        # State should still be cleaned up despite external errors
        assert manager.action_clients == {}
        # Verify error was logged
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Error destroying action client" in error_call
        assert "test_action" in error_call

    def test_shutdown_with_pending_goals(self, sample_action_config, mocker):
        """Test shutdown cleans up pending goals"""
        # Mock client and goal handle
        mock_client = mocker.Mock()
        mock_goal_handle = mocker.Mock()

        manager = ActionManager({"test_action": sample_action_config})
        manager.action_clients = {"test_action": mock_client}
        manager.goal_handles = {"test_action": mock_goal_handle}

        manager.shutdown()

        # Both clients and goals should be cleaned up
        assert manager.action_clients == {}
        assert manager.goal_handles == {}

    def test_skip_server_wait_when_disabled(
        self, mock_node, mock_action_client, mock_import_module, mocker
    ):
        """Test skip server wait when configured"""
        config = ActionConfig(
            type="example_interfaces/action/Fibonacci",
            name="/test_action",
            wait_for_server=False,  # Key configuration: don't wait
        )

        mock_client = mocker.Mock()
        mock_action_client.return_value = mock_client
        mock_import_module.return_value = mocker.Mock()

        manager = ActionManager({"test_action": config})
        manager.initialize_clients(mock_node)

        # Should not call wait_for_server when disabled
        mock_client.wait_for_server.assert_not_called()

    def test_multiple_action_management(
        self, mock_node, mock_action_client, mock_import_module, mocker
    ):
        """Test managing multiple actions correctly"""
        config1 = ActionConfig(
            type="example_interfaces/action/Fibonacci",
            name="/action1",
        )
        config2 = ActionConfig(
            type="example_interfaces/action/Fibonacci",
            name="/action2",
        )

        configs = {"act1": config1, "act2": config2}
        manager = ActionManager(configs)

        mock_client1 = mocker.Mock()
        mock_client2 = mocker.Mock()
        mock_action_client.side_effect = [mock_client1, mock_client2]
        mock_import_module.return_value = mocker.Mock()

        manager.initialize_clients(mock_node)

        # Should manage both actions
        assert len(manager.action_clients) == 2
        assert "act1" in manager.action_clients
        assert "act2" in manager.action_clients


class TestActionManagerCalling:
    """Test action calling functionality"""

    @pytest.mark.asyncio
    async def test_call_unconfigured_action(self):
        """Test calling action that doesn't exist"""
        manager = ActionManager({})

        with pytest.raises(ValueError, match="Action method 'unknown' not available"):
            await manager.call_action("unknown", None)

    @pytest.mark.asyncio
    async def test_successful_action_call_flow(self, mocker, sample_action_config):
        """Test complete successful action call flow"""
        # Mock successful external action
        mock_client = mocker.Mock()
        mock_goal_handle = mocker.Mock()
        mock_goal_handle.accepted = True
        mock_result = mocker.Mock()

        # Goal accepted
        goal_future = asyncio.Future()
        goal_future.set_result(mock_goal_handle)
        mock_client.send_goal_async.return_value = goal_future

        # Result returned
        result_future = asyncio.Future()
        result_future.set_result(mock_result)
        mock_goal_handle.get_result_async.return_value = result_future

        manager = ActionManager({"test_action": sample_action_config})
        manager.action_clients["test_action"] = mock_client

        goal_msg = mocker.Mock()
        result = await manager.call_action("test_action", goal_msg)

        # Verify business logic: goal sent, result returned, cleanup done
        mock_client.send_goal_async.assert_called_once_with(goal_msg)
        mock_goal_handle.get_result_async.assert_called_once()
        assert result == mock_result
        # Goal should be cleaned up after completion
        assert "test_action" not in manager.goal_handles

    @pytest.mark.asyncio
    async def test_call_action_goal_rejected(self, mocker, sample_action_config):
        """Test handling when action goal is rejected by server"""
        # Mock external action server that rejects goals
        mock_client = mocker.Mock()
        mock_goal_handle = mocker.Mock()
        mock_goal_handle.accepted = False  # External server rejects

        goal_future = asyncio.Future()
        goal_future.set_result(mock_goal_handle)
        mock_client.send_goal_async.return_value = goal_future

        manager = ActionManager({"test_action": sample_action_config})
        manager.action_clients["test_action"] = mock_client

        # Should handle external rejection appropriately
        with pytest.raises(RuntimeError, match="Goal rejected by action server"):
            await manager.call_action("test_action", None)

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_action(self):
        """Test canceling action that doesn't exist"""
        manager = ActionManager({})

        result = await manager.cancel_action("unknown")
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_active_action(self, mocker, sample_action_config):
        """Test successful cancellation of active action"""
        # Mock active goal
        mock_goal_handle = mocker.Mock()
        cancel_future = asyncio.Future()
        cancel_future.set_result(None)  # Cancellation succeeds
        mock_goal_handle.cancel_goal_async.return_value = cancel_future

        manager = ActionManager({"test_action": sample_action_config})
        manager.goal_handles["test_action"] = mock_goal_handle

        result = await manager.cancel_action("test_action")

        # Should successfully cancel and clean up
        assert result is True
        mock_goal_handle.cancel_goal_async.assert_called_once()
        assert "test_action" not in manager.goal_handles


class TestActionManagerErrorHandling:
    """Test timeout, failures, and error scenarios"""

    def test_initialize_clients_creation_failure(
        self, mock_node, mock_action_client, mock_logger, sample_action_config
    ):
        """Test handling when ROS action client creation fails"""
        mock_logger_instance = mock_logger("action_manager")
        # Mock the external ROS boundary
        mock_action_client.side_effect = Exception("ROS node unavailable")

        action_configs = {"test_action": sample_action_config}
        manager = ActionManager(action_configs)

        # This should handle the external failure gracefully
        manager.initialize_clients(mock_node)

        # Verify failed client is not added to action_clients
        assert "test_action" not in manager.action_clients
        # Verify error was logged
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Failed to create action client" in error_call
        assert sample_action_config.name in error_call

    def test_initialize_clients_server_not_available(
        self,
        mock_node,
        mock_action_client,
        sample_action_config,
        mock_import_module,
        mocker,
    ):
        """Test handling when action server is not running"""
        # Mock external ROS system behavior
        mock_client = mocker.Mock()
        mock_client.wait_for_server.return_value = False  # Server not available
        mock_action_client.return_value = mock_client
        mock_import_module.return_value = mocker.Mock()

        action_configs = {"test_action": sample_action_config}
        manager = ActionManager(action_configs)

        manager.initialize_clients(mock_node)

        # Client should still be registered even if server not available
        assert "test_action" in manager.action_clients

    @pytest.mark.asyncio
    async def test_call_action_send_goal_timeout(self, mocker, fast_action_config):
        """Test action send goal timeout handling"""
        # Mock external slow action server
        mock_client = mocker.Mock()
        slow_future = asyncio.Future()  # Never completes
        mock_client.send_goal_async.return_value = slow_future

        manager = ActionManager({"fast_action": fast_action_config})
        manager.action_clients["fast_action"] = mock_client

        # Should timeout due to external action server being slow
        with pytest.raises(asyncio.TimeoutError) as exc_info:
            await manager.call_action("fast_action", None)

        # Verify timeout error mentions the action and timeout value
        error_msg = str(exc_info.value)
        assert fast_action_config.name in error_msg
        assert "Send goal" in error_msg
        assert str(fast_action_config.send_goal_timeout) in error_msg

    @pytest.mark.asyncio
    async def test_call_action_result_timeout_with_cancellation(
        self, mocker, fast_action_config
    ):
        """Test action result timeout with automatic cancellation"""
        # Mock action that accepts goal but takes too long to complete
        mock_client = mocker.Mock()
        mock_goal_handle = mocker.Mock()
        mock_goal_handle.accepted = True

        # Goal accepted quickly
        goal_future = asyncio.Future()
        goal_future.set_result(mock_goal_handle)
        mock_client.send_goal_async.return_value = goal_future

        # Result takes too long
        slow_result_future = asyncio.Future()  # Never completes
        mock_goal_handle.get_result_async.return_value = slow_result_future

        # Cancellation succeeds
        cancel_future = asyncio.Future()
        cancel_future.set_result(None)
        mock_goal_handle.cancel_goal_async.return_value = cancel_future

        manager = ActionManager({"fast_action": fast_action_config})
        manager.action_clients["fast_action"] = mock_client

        # Should timeout and attempt cancellation
        with pytest.raises(asyncio.TimeoutError) as exc_info:
            await manager.call_action("fast_action", None)

        # Verify timeout error and that cancellation was attempted
        error_msg = str(exc_info.value)
        assert fast_action_config.name in error_msg
        assert "timed out" in error_msg
        mock_goal_handle.cancel_goal_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_cancel_action_timeout(self, mocker, fast_action_config):
        """Test action cancellation timeout"""
        # Mock action with active goal that's slow to cancel
        mock_goal_handle = mocker.Mock()
        slow_cancel_future = asyncio.Future()  # Never completes
        mock_goal_handle.cancel_goal_async.return_value = slow_cancel_future

        manager = ActionManager({"fast_action": fast_action_config})
        manager.goal_handles["fast_action"] = mock_goal_handle

        # Should timeout on cancellation
        result = await manager.cancel_action("fast_action")

        assert result is False
        # Goal should be cleaned up even if cancellation times out
        assert "fast_action" not in manager.goal_handles


class TestActionManagerGoalHandling:
    """Test goal submission, tracking, cancellation, results"""

    @pytest.mark.asyncio
    async def test_action_goal_tracking(self, mocker, sample_action_config):
        """Test that active goals are properly tracked"""
        # Mock action that accepts goal but doesn't complete immediately
        mock_client = mocker.Mock()
        mock_goal_handle = mocker.Mock()
        mock_goal_handle.accepted = True

        goal_future = asyncio.Future()
        goal_future.set_result(mock_goal_handle)
        mock_client.send_goal_async.return_value = goal_future

        # Don't complete the result future - simulate ongoing action
        incomplete_future = asyncio.Future()
        mock_goal_handle.get_result_async.return_value = incomplete_future

        manager = ActionManager({"test_action": sample_action_config})
        manager.action_clients["test_action"] = mock_client

        # Start action call (it will hang waiting for result)
        goal_msg = mocker.Mock()
        action_task = asyncio.create_task(manager.call_action("test_action", goal_msg))

        # Give it a moment to process the goal
        await asyncio.sleep(0.001)

        # Business logic: goal should be tracked while active
        assert "test_action" in manager.goal_handles
        assert manager.goal_handles["test_action"] == mock_goal_handle

        # Clean up the hanging task
        action_task.cancel()
        try:
            await action_task
        except asyncio.CancelledError:
            pass
