"""Unit tests for topic_manager.py"""

import pytest
import json

from robot_runtime.ros2.topic_manager import TopicManager

pytestmark = pytest.mark.unit


class TestTopicManagerLifecycle:
    """Test initialization, configuration, and shutdown"""

    def test_topic_manager_initialization(
        self, sample_subscriber_config, sample_publisher_config
    ):
        """Test TopicManager initializes with correct configuration"""
        subscriber_configs = {"test_sub": sample_subscriber_config}
        publisher_configs = {"test_pub": sample_publisher_config}
        manager = TopicManager(subscriber_configs, publisher_configs)

        assert manager.subscriber_configs == subscriber_configs
        assert manager.publisher_configs == publisher_configs
        assert manager.subscriptions == {}
        assert manager.publishers == {}
        assert manager.callback_group is not None
        assert manager.topic_callback is None

    def test_topic_manager_empty_initialization(self):
        """Test TopicManager handles empty configuration"""
        manager = TopicManager({}, {})

        assert manager.subscriber_configs == {}
        assert manager.publisher_configs == {}
        assert manager.subscriptions == {}
        assert manager.publishers == {}
        assert manager.callback_group is not None
        assert manager.topic_callback is None

    def test_set_callback(self, sample_subscriber_config, sample_publisher_config):
        """Test setting topic callback function"""
        manager = TopicManager(
            {"test_sub": sample_subscriber_config},
            {"test_pub": sample_publisher_config},
        )

        def test_callback(topic, message):
            _ = topic, message  # Acknowledge parameters
            return True

        manager.set_callback(test_callback)
        assert manager.topic_callback == test_callback

    def test_shutdown_success(
        self, sample_subscriber_config, sample_publisher_config, mocker
    ):
        """Test successful shutdown of all topics"""
        mock_subscription = mocker.Mock()
        mock_publisher = mocker.Mock()

        manager = TopicManager(
            {"sub": sample_subscriber_config}, {"pub": sample_publisher_config}
        )
        manager.subscriptions = {"sub": mock_subscription}
        manager.publishers = {"pub": mock_publisher}

        manager.shutdown()

        # Verify shutdown behavior
        mock_subscription.destroy.assert_called_once()
        mock_publisher.destroy.assert_called_once()
        assert manager.subscriptions == {}
        assert manager.publishers == {}

    def test_shutdown_with_errors(
        self, mock_logger, sample_subscriber_config, sample_publisher_config, mocker
    ):
        """Test shutdown handles destruction errors gracefully"""
        mock_logger_instance = mock_logger("topic_manager")
        mock_subscription = mocker.Mock()
        mock_publisher = mocker.Mock()

        # Set up side effects for errors
        mock_subscription.destroy.side_effect = Exception("Sub destroy failed")
        mock_publisher.destroy.side_effect = Exception("Pub destroy failed")

        manager = TopicManager(
            {"sub": sample_subscriber_config}, {"pub": sample_publisher_config}
        )
        manager.subscriptions = {"sub": mock_subscription}
        manager.publishers = {"pub": mock_publisher}

        manager.shutdown()

        # Should still attempt to destroy and clean up state despite errors
        mock_subscription.destroy.assert_called_once()
        mock_publisher.destroy.assert_called_once()
        assert manager.subscriptions == {}
        assert manager.publishers == {}
        # Verify errors were logged
        assert mock_logger_instance.error.call_count == 2

    def test_shutdown_empty_manager(self):
        """Test shutdown of empty topic manager"""
        manager = TopicManager({}, {})

        manager.shutdown()  # Should not raise
        assert manager.subscriptions == {}
        assert manager.publishers == {}


class TestTopicManagerSubscribing:
    """Test topic subscription functionality"""

    def test_initialize_subscribers_success(
        self, mock_node, sample_subscriber_config, mocker
    ):
        """Test successful initialization of topic subscribers"""
        mock_subscription = mocker.Mock()
        mock_node.create_subscription.return_value = mock_subscription

        subscriber_configs = {"test_sub": sample_subscriber_config}
        manager = TopicManager(subscriber_configs, {})

        # Set callback before initialization
        def test_callback(topic, message):
            _ = topic, message
            return True

        manager.set_callback(test_callback)

        manager.initialize_subscribers(mock_node)

        mock_node.create_subscription.assert_called_once()
        call_args = mock_node.create_subscription.call_args
        assert call_args[1]["msg_type"] == sample_subscriber_config.type_class
        assert call_args[1]["topic"] == sample_subscriber_config.name
        assert call_args[1]["callback_group"] == manager.callback_group
        # QoS should be the result of to_ros_qos() or default 10
        assert "qos_profile" in call_args[1]

        assert "test_sub" in manager.subscriptions
        assert manager.subscriptions["test_sub"] == mock_subscription

    def test_handle_message_success(
        self, mock_msg_to_dict, sample_subscriber_config, mocker
    ):
        """Test successful message handling"""

        manager = TopicManager({"test_sub": sample_subscriber_config}, {})
        test_callback = mocker.Mock(return_value=True)
        manager.set_callback(test_callback)

        # Mock message conversion
        mock_msg = mocker.Mock()
        mock_msg.__class__ = sample_subscriber_config.type_class
        mock_msg_to_dict.return_value = {"data": "test_message"}

        manager._handle_message("test_sub", sample_subscriber_config, mock_msg)

        # Verify JSON conversion and callback
        expected_json = json.dumps(
            {"data": "test_message", "__topic__": "test_sub"}, separators=(",", ":")
        )
        test_callback.assert_called_once_with("test_sub", expected_json)

    def test_handle_message_type_mismatch(self, mocker, sample_subscriber_config):
        """Test handling message with wrong type"""

        manager = TopicManager({"test_sub": sample_subscriber_config}, {})
        test_callback = mocker.Mock(return_value=True)
        manager.set_callback(test_callback)

        # Wrong message type
        mock_msg = mocker.Mock()
        mock_msg.__class__ = str  # Wrong type

        manager._handle_message("test_sub", sample_subscriber_config, mock_msg)

        test_callback.assert_not_called()

    def test_message_to_json_success(
        self, mocker, mock_msg_to_dict, sample_subscriber_config
    ):
        """Test successful message to JSON conversion"""

        manager = TopicManager({"test_sub": sample_subscriber_config}, {})

        mock_msg = mocker.Mock()
        mock_msg_to_dict.return_value = {"data": "test_value", "count": 42}

        result = manager._message_to_json(mock_msg, "test_topic")

        expected = json.dumps(
            {"data": "test_value", "count": 42, "__topic__": "test_topic"},
            separators=(",", ":"),
        )
        assert result == expected


class TestTopicManagerPublishing:
    """Test topic publishing functionality"""

    def test_initialize_publishers_success(
        self, mock_node, sample_publisher_config, mocker
    ):
        """Test successful initialization of topic publishers"""
        mock_publisher = mocker.Mock()
        mock_node.create_publisher.return_value = mock_publisher

        publisher_configs = {"test_pub": sample_publisher_config}
        manager = TopicManager({}, publisher_configs)

        manager.initialize_publishers(mock_node)

        mock_node.create_publisher.assert_called_once()
        call_args = mock_node.create_publisher.call_args
        assert call_args[1]["msg_type"] == sample_publisher_config.type_class
        assert call_args[1]["topic"] == sample_publisher_config.name
        assert call_args[1]["callback_group"] == manager.callback_group
        # QoS should be the result of to_ros_qos() or default 10
        assert "qos_profile" in call_args[1]

        assert "test_pub" in manager.publishers
        assert manager.publishers["test_pub"] == mock_publisher

    @pytest.fixture
    def initialized_manager(self, mocker, sample_publisher_config):
        """Fixture providing an initialized TopicManager with publisher"""
        mock_node = mocker.Mock()
        mock_publisher = mocker.Mock()
        mock_node.create_publisher.return_value = mock_publisher

        publisher_configs = {"test_pub": sample_publisher_config}
        manager = TopicManager({}, publisher_configs)
        manager.initialize_publishers(mock_node)

        return manager, mock_publisher

    def test_publish_success(
        self, initialized_manager, sample_publisher_config, mocker
    ):
        """Test successful message publishing"""
        manager, mock_publisher = initialized_manager

        mock_msg = mocker.Mock()
        mock_msg.__class__ = sample_publisher_config.type_class

        manager.publish("test_pub", mock_msg)

        mock_publisher.publish.assert_called_once_with(mock_msg)

    def test_publish_topic_not_configured(self, initialized_manager, mocker):
        """Test publishing to non-existent topic"""
        manager, _ = initialized_manager

        mock_msg = mocker.Mock()

        with pytest.raises(
            ValueError, match="Publisher topic 'nonexistent' not available"
        ):
            manager.publish("nonexistent", mock_msg)

    def test_publish_message_type_mismatch(self, initialized_manager, mocker):
        """Test publishing message with wrong type"""
        manager, mock_publisher = initialized_manager

        mock_msg = mocker.Mock()
        mock_msg.__class__ = str  # Wrong type

        with pytest.raises(RuntimeError, match="Message type mismatch"):
            manager.publish("test_pub", mock_msg)

        mock_publisher.publish.assert_not_called()


class TestTopicManagerErrorHandling:
    """Test error scenarios and failure handling"""

    def test_initialize_subscribers_no_callback(
        self, mock_logger, mock_node, sample_subscriber_config
    ):
        """Test initialization fails without callback set"""
        mock_logger_instance = mock_logger("topic_manager")
        subscriber_configs = {"test_sub": sample_subscriber_config}
        manager = TopicManager(subscriber_configs, {})

        manager.initialize_subscribers(mock_node)

        mock_node.create_subscription.assert_not_called()
        mock_logger_instance.error.assert_called_with(
            "Topic callback must be set before initializing subscribers"
        )

    def test_initialize_subscribers_creation_failure(
        self, mock_logger, mock_node, sample_subscriber_config, mocker
    ):
        """Test handling of subscriber creation failures"""
        mock_logger_instance = mock_logger("topic_manager")
        mock_node.create_subscription.side_effect = Exception("Creation failed")

        subscriber_configs = {"test_sub": sample_subscriber_config}
        manager = TopicManager(subscriber_configs, {})

        test_callback = mocker.Mock(return_value=True)
        manager.set_callback(test_callback)

        manager.initialize_subscribers(mock_node)

        assert "test_sub" not in manager.subscriptions
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Failed to create subscriber" in error_call
        assert sample_subscriber_config.name in error_call

    def test_initialize_publishers_creation_failure(
        self, mock_logger, mock_node, sample_publisher_config
    ):
        """Test handling of publisher creation failures"""
        mock_logger_instance = mock_logger("topic_manager")
        mock_node.create_publisher.side_effect = Exception("Creation failed")

        publisher_configs = {"test_pub": sample_publisher_config}
        manager = TopicManager({}, publisher_configs)

        manager.initialize_publishers(mock_node)

        assert "test_pub" not in manager.publishers
        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Failed to create publisher" in error_call
        assert sample_publisher_config.name in error_call

    def test_message_to_json_error(
        self, mocker, mock_logger, mock_msg_to_dict, sample_subscriber_config
    ):
        """Test message to JSON conversion error handling"""
        mock_logger_instance = mock_logger("topic_manager")

        manager = TopicManager({"test_sub": sample_subscriber_config}, {})

        mock_msg = mocker.Mock()
        mock_msg_to_dict.side_effect = Exception("Conversion error")

        result = manager._message_to_json(mock_msg, "test_topic")

        expected = json.dumps({"__error__": "Failed to convert ROS message"})
        assert result == expected
        mock_logger_instance.error.assert_called_once()

    def test_publish_general_failure(
        self, mock_logger, mocker, sample_publisher_config
    ):
        """Test handling of general publishing failures"""
        mock_logger_instance = mock_logger("topic_manager")
        mock_node = mocker.Mock()
        mock_publisher = mocker.Mock()
        mock_node.create_publisher.return_value = mock_publisher

        publisher_configs = {"test_pub": sample_publisher_config}
        manager = TopicManager({}, publisher_configs)
        manager.initialize_publishers(mock_node)

        # Get the config from the manager to get the correct type
        config = list(manager.publisher_configs.values())[0]
        mock_msg = mocker.Mock()
        mock_msg.__class__ = config.type_class
        mock_publisher.publish.side_effect = Exception("Publish failed")

        with pytest.raises(Exception, match="Publish failed"):
            manager.publish("test_pub", mock_msg)

        mock_logger_instance.error.assert_called_once()
        error_call = mock_logger_instance.error.call_args[0][0]
        assert "Failed to publish" in error_call
