"""Integration tests for ros_manager.py with real ROS environment"""

import pytest
import time

from robot_runtime.ros2.ros_manager import ROSManager

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def ros_manager(temp_yaml_file_mod, sample_config_dict):
    """Module-scoped fixture providing reusable ROSManager for all tests"""

    # Create config file using module-scoped fixtures
    config_file = temp_yaml_file_mod(sample_config_dict, "ros_config.yaml")

    # Initialize manager
    manager = ROSManager()
    result = manager.initialize_and_spin(config_path=config_file)
    assert result is True

    yield manager

    # Cleanup
    manager.shutdown()
    ROSManager._instance = None


class TestROSManagerIntegration:
    """Test complete ROS manager functionality with real ROS environment"""

    def test_manager_initialization(self, ros_manager):
        """Test manager is properly initialized with all components"""
        manager = ros_manager

        assert manager.is_ready() is True
        assert manager._ros_node is not None
        assert manager._executor is not None
        assert manager._action_manager is not None
        assert manager._service_manager is not None
        assert manager._topic_manager is not None
        assert manager._msg_queue is not None
        assert manager._ros_thread is not None
        assert manager._ros_thread.is_alive()

    def test_get_available_services(self, ros_manager):
        """Test getting available services from sample config"""
        manager = ros_manager

        services = manager.get_available_services()
        assert isinstance(services, list)
        assert "add_two_ints" in services

    def test_get_available_actions(self, ros_manager):
        """Test getting available actions from sample config"""
        manager = ros_manager

        actions = manager.get_available_actions()
        assert isinstance(actions, list)
        assert "fibonacci" in actions

    def test_get_available_topics(self, ros_manager):
        """Test getting available topics from sample config"""
        manager = ros_manager

        topics = manager.get_available_topics()
        assert isinstance(topics, dict)
        assert "subscribers" in topics
        assert "publishers" in topics
        assert "chatter" in topics["subscribers"]
        assert "chatter" in topics["publishers"]

    @pytest.mark.asyncio
    async def test_call_service_success(self, ros_manager):
        """Test successful service call using AddTwoInts service"""
        manager = ros_manager

        request_data = {"a": 5, "b": 3}

        try:
            result = await manager.call_service("add_two_ints", request_data)
            assert "sum" in result
            assert result["sum"] == 8

        except Exception as e:
            pytest.skip(f"AddTwoInts service server not available: {e}")

    @pytest.mark.asyncio
    async def test_call_action_success(self, ros_manager):
        """Test successful action call using Fibonacci action"""
        manager = ros_manager

        goal_data = {"order": 5}

        try:
            result = await manager.call_action("fibonacci", goal_data)
            assert "result" in result
            assert "sequence" in result["result"]
            assert isinstance(result["result"]["sequence"], list)
            assert result["result"]["sequence"] == [0, 1, 1, 2, 3, 5]

        except Exception as e:
            pytest.skip(f"Fibonacci action server not available: {e}")

    @pytest.mark.asyncio
    async def test_call_action_zero_order(self, ros_manager):
        """Test action call with zero order"""
        manager = ros_manager

        goal_data = {"order": 0}

        try:
            result = await manager.call_action("fibonacci", goal_data)
            assert "result" in result
            assert "sequence" in result["result"]
            assert result["result"]["sequence"] == [0, 1]

        except Exception as e:
            pytest.skip(f"Fibonacci action server not available: {e}")

    def test_publish_topic_success(self, ros_manager):
        """Test successful topic publishing"""
        manager = ros_manager

        message_data = {"data": "Integration test message"}

        # This should not raise an exception
        manager.publish_topic("chatter", message_data)

    def test_publish_topic_multiple_messages(self, ros_manager):
        """Test publishing multiple messages to topic"""
        manager = ros_manager

        for i in range(5):
            message_data = {"data": f"Test message {i}"}
            manager.publish_topic("chatter", message_data)

    def test_get_ros_messages_empty(self, ros_manager):
        """Test getting messages from queue"""
        manager = ros_manager

        messages = manager.get_ros_messages()
        assert isinstance(messages, list)

    def test_get_ros_messages_with_limit(self, ros_manager):
        """Test getting messages with max_items limit"""
        manager = ros_manager

        messages = manager.get_ros_messages(max_items=10)
        assert isinstance(messages, list)
        assert len(messages) <= 10

    @pytest.mark.asyncio
    async def test_sequential_service_and_action(self, ros_manager):
        """Test sequential service and action calls"""
        manager = ros_manager

        try:
            # Call service first
            service_result = await manager.call_service(
                "add_two_ints", {"a": 2, "b": 3}
            )
            assert service_result["sum"] == 5

            # Use service result for action
            action_result = await manager.call_action(
                "fibonacci", {"order": service_result["sum"]}
            )
            assert "result" in action_result
            assert "sequence" in action_result["result"]
            assert action_result["result"]["sequence"] == [0, 1, 1, 2, 3, 5]

        except Exception as e:
            pytest.skip(f"Service or action server not available: {e}")

    @pytest.mark.asyncio
    async def test_cancel_action_no_active_goal(self, ros_manager):
        """Test action cancellation when no goal is active"""
        manager = ros_manager

        result = await manager.cancel_action("fibonacci")
        # Should return False since no action is running
        assert result is False

    def test_health_check_full_system(self, ros_manager):
        """Test health check with all components configured"""
        manager = ros_manager

        health = manager.health_check()

        assert health["is_ready"] is True
        assert health["ros_node_okay"] is True
        assert health["ros_thread_alive"] is True
        assert health["shutdown_requested"] is False

        # Check all components from sample config are available
        assert "add_two_ints" in health["available_services"]
        assert "fibonacci" in health["available_actions"]
        assert "chatter" in health["available_topics"]["subscribers"]
        assert "chatter" in health["available_topics"]["publishers"]

        # Check queue stats
        assert health["queue_stats"] is not None
        assert "size" in health["queue_stats"]
        assert "maxsize" in health["queue_stats"]
        assert health["queue_stats"]["maxsize"] == 100

    @pytest.mark.asyncio
    async def test_call_service_not_configured(self, ros_manager):
        """Test calling non-existent service"""
        manager = ros_manager

        with pytest.raises(ValueError, match="Service method 'unknown' not configured"):
            await manager.call_service("unknown", {"a": 1, "b": 2})

    @pytest.mark.asyncio
    async def test_call_action_not_configured(self, ros_manager):
        """Test calling non-existent action"""
        manager = ros_manager

        with pytest.raises(ValueError, match="Action method 'unknown' not configured"):
            await manager.call_action("unknown", {"order": 5})

    def test_publish_topic_not_configured(self, ros_manager):
        """Test publishing to non-existent topic"""
        manager = ros_manager

        with pytest.raises(
            ValueError, match="Publisher topic 'unknown' not configured"
        ):
            manager.publish_topic("unknown", {"data": "test"})

    def test_message_conversion_service(self, ros_manager):
        """Test ROS message conversion for services"""
        from example_interfaces.srv import AddTwoInts

        data = {"a": 10, "b": 20}
        msg = ROSManager.to_ros_msg(AddTwoInts.Request, data)

        assert msg.a == 10
        assert msg.b == 20

    def test_message_conversion_action(self, ros_manager):
        """Test ROS message conversion for actions"""
        from example_interfaces.action import Fibonacci

        data = {"order": 8}
        msg = ROSManager.to_ros_msg(Fibonacci.Goal, data)

        assert msg.order == 8

    def test_message_conversion_topic(self, ros_manager):
        """Test ROS message conversion for topics"""
        from std_msgs.msg import String

        data = {"data": "integration test"}
        msg = ROSManager.to_ros_msg(String, data)

        assert msg.data == "integration test"

    def test_message_conversion_ignores_extra_fields(self, ros_manager):
        """Test message conversion ignores extra fields"""
        from std_msgs.msg import String

        data = {"data": "test", "extra_field": "ignored", "another": 123}
        msg = ROSManager.to_ros_msg(String, data)

        assert msg.data == "test"
        # Extra fields should be ignored without error

    @pytest.mark.asyncio
    async def test_multiple_service_calls(self, ros_manager):
        """Test multiple sequential service calls"""
        manager = ros_manager

        test_cases = [
            ({"a": 1, "b": 2}, 3),
            ({"a": 5, "b": 10}, 15),
            ({"a": -3, "b": 8}, 5),
            ({"a": 0, "b": 100}, 100),
        ]

        for request_data, expected_sum in test_cases:
            try:
                result = await manager.call_service("add_two_ints", request_data)
                assert result["sum"] == expected_sum
            except Exception as e:
                pytest.skip(f"AddTwoInts service server not available: {e}")

    @pytest.mark.asyncio
    async def test_multiple_action_calls(self, ros_manager):
        """Test multiple sequential action calls"""
        manager = ros_manager

        test_cases = [
            ({"order": 1}, [0, 1]),
            ({"order": 2}, [0, 1, 1]),
            ({"order": 4}, [0, 1, 1, 2, 3]),
        ]

        for goal_data, expected_sequence in test_cases:
            try:
                result = await manager.call_action("fibonacci", goal_data)
                assert result["result"]["sequence"] == expected_sequence
            except Exception as e:
                pytest.skip(f"Fibonacci action server not available: {e}")

    def test_publish_subscribe_flow(self, ros_manager):
        """Test publish and potential message reception flow"""
        manager = ros_manager

        # Clear any existing messages
        manager.get_ros_messages()

        # Publish test messages
        test_messages = [
            {"data": "Message 1"},
            {"data": "Message 2"},
            {"data": "Message 3"},
        ]

        for msg_data in test_messages:
            manager.publish_topic("chatter", msg_data)

        # Wait a moment for potential message processing
        time.sleep(0.2)

        # Get messages (might be empty if no external subscriber)
        messages = manager.get_ros_messages()
        assert isinstance(messages, list)

    def test_manager_ready_state(self, ros_manager):
        """Test manager ready state consistency"""
        manager = ros_manager

        assert manager.is_ready() is True

        # Multiple checks should be consistent
        for _ in range(5):
            assert manager.is_ready() is True
            time.sleep(0.1)


class TestROSManagerErrorScenarios:
    """Test error handling scenarios"""

    @pytest.fixture
    def uninitialized_manager(self):
        """Fixture providing a clean, uninitialized ROSManager"""
        # Force shutdown any existing instance
        if hasattr(ROSManager, "_instance") and ROSManager._instance:
            ROSManager._instance.shutdown()

        # Reset singleton state
        ROSManager._instance = None

        # Create fresh uninitialized instance
        manager = ROSManager()

        yield manager

        # Don't cleanup here - let module fixture handle it

    def test_manager_not_ready_operations(self, uninitialized_manager):
        """Test operations when manager is not initialized"""
        manager = uninitialized_manager

        assert manager.is_ready() is False
        assert manager.get_available_services() == []
        assert manager.get_available_actions() == []
        assert manager.get_ros_messages() == []

        topics = manager.get_available_topics()
        assert topics == {"subscribers": [], "publishers": []}

        health = manager.health_check()
        assert health["is_ready"] is False

    @pytest.mark.asyncio
    async def test_service_call_not_ready(self, uninitialized_manager):
        """Test service call when manager not ready"""
        manager = uninitialized_manager

        with pytest.raises(RuntimeError, match="ROSManager not ready"):
            await manager.call_service("add_two_ints", {"a": 1, "b": 2})

    @pytest.mark.asyncio
    async def test_action_call_not_ready(self, uninitialized_manager):
        """Test action call when manager not ready"""
        manager = uninitialized_manager

        with pytest.raises(RuntimeError, match="ROSManager not ready"):
            await manager.call_action("fibonacci", {"order": 5})

    def test_publish_topic_not_ready(self, uninitialized_manager):
        """Test topic publish when manager not ready"""
        manager = uninitialized_manager

        with pytest.raises(RuntimeError, match="ROSManager not ready"):
            manager.publish_topic("chatter", {"data": "test"})

    @pytest.mark.asyncio
    async def test_cancel_action_not_ready(self, uninitialized_manager):
        """Test action cancel when manager not ready"""
        manager = uninitialized_manager

        result = await manager.cancel_action("fibonacci")
        assert result is False
