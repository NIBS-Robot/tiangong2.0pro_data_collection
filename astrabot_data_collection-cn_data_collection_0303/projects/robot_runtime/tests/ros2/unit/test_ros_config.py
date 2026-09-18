"""Unit tests for config_schema.py"""

import pytest

from robot_runtime.ros2.config_schema import (
    ROSTypeBase,
    ROSClientConfig,
    ServiceConfig,
    ActionConfig,
    SubscriberConfig,
    PublisherConfig,
    QoSProfiles,
    QoSReliability,
    QoSDurability,
    ROSConfig,
    load_ros_config,
)

pytestmark = pytest.mark.unit


class TestROSTypeBase:
    """Test ROSTypeBase type resolution functionality"""

    @pytest.mark.parametrize(
        "ros_type,expected_module,expected_class",
        [
            ("std_msgs/msg/String", "std_msgs.msg", "String"),
            (
                "example_interfaces/srv/AddTwoInts",
                "example_interfaces.srv",
                "AddTwoInts",
            ),
            (
                "example_interfaces/action/Fibonacci",
                "example_interfaces.action",
                "Fibonacci",
            ),
        ],
    )
    def test_resolve_type_class_success(
        self, mock_import_module, ros_type, expected_module, expected_class
    ):
        """Test successful type resolution for valid ROS types"""
        # Mock the module and class
        mock_class = type("MockClass", (), {})
        mock_module = type("MockModule", (), {expected_class: mock_class})
        mock_import_module.return_value = mock_module

        config = ROSTypeBase(type=ros_type)
        result = config.resolve_type_class()

        # Verify correct module import
        mock_import_module.assert_called_once_with(expected_module)
        # Verify correct class returned
        assert result == mock_class

    def test_resolve_type_class_caches_result(self, mock_import_module):
        """Test that resolved types are cached on subsequent calls"""
        mock_class = type("MockString", (), {})
        mock_module = type("MockModule", (), {"String": mock_class})
        mock_import_module.return_value = mock_module

        config = ROSTypeBase(type="std_msgs/msg/String")

        # First call
        result1 = config.resolve_type_class()
        # Second call
        result2 = config.resolve_type_class()

        # Should only import once due to caching
        mock_import_module.assert_called_once_with("std_msgs.msg")
        # Should return same object
        assert result1 is result2
        assert result1 == mock_class

    def test_resolve_type_class_module_not_found(self, mock_import_module):
        """Test handling when ROS module doesn't exist"""
        mock_import_module.side_effect = ImportError(
            "No module named 'nonexistent_msgs.msg'"
        )

        config = ROSTypeBase(type="nonexistent_msgs/msg/String")

        with pytest.raises(ImportError, match="No module named 'nonexistent_msgs.msg'"):
            config.resolve_type_class()

    @pytest.mark.parametrize(
        "invalid_type,error_pattern",
        [
            ("", "Invalid ROS type format"),
            ("single_part", "Invalid ROS type format"),
            ("only/two_parts", "Invalid ROS type format"),
            ("too/many/parts/here", "Invalid ROS type format"),
        ],
    )
    def test_resolve_type_class_validates_format(self, invalid_type, error_pattern):
        """Test validation of ROS type format"""
        config = ROSTypeBase(type=invalid_type)

        with pytest.raises(ValueError, match=error_pattern):
            config.resolve_type_class()


class TestROSClientConfig:
    """Test ROSClientConfig base functionality"""

    def test_default_initialization(self):
        """Test client config with default values"""
        config = ROSClientConfig(type="/test_type", name="/test_service")

        assert config.process_timeout == 10.0
        assert config.wait_for_server is True
        assert config.wait_for_server_timeout == 1.0


class TestServiceConfig:
    """Test ServiceConfig specific functionality"""

    def test_service_config_inherits_properly(self, sample_service_config):
        """Test that ServiceConfig inherits from ROSClientConfig"""
        assert isinstance(sample_service_config, ROSClientConfig)
        assert isinstance(sample_service_config, ServiceConfig)

    def test_service_config_accepts_custom_values(self, sample_service_config):
        """Test service config with custom timeout values"""
        assert sample_service_config.type == "example_interfaces/srv/AddTwoInts"
        assert sample_service_config.name == "/add_two_ints"
        assert sample_service_config.process_timeout == 5.0
        assert sample_service_config.wait_for_server is True
        assert sample_service_config.wait_for_server_timeout == 2.0


class TestActionConfig:
    """Test ActionConfig specific functionality"""

    def test_action_config_extra_defaults(self):
        """Test action config extra default values"""
        config = ActionConfig(
            type="example_interfaces/action/Fibonacci", name="/test_action"
        )

        assert config.send_goal_timeout == 5.0
        assert config.action_cancel_timeout == 5.0

    def test_action_config_inherits_properly(self, sample_action_config):
        """Test that ActionConfig inherits from ROSClientConfig"""
        assert isinstance(sample_action_config, ROSClientConfig)
        assert isinstance(sample_action_config, ActionConfig)

    def test_action_config_accepts_custom_values(self, sample_action_config):
        """Test action config with custom timeout values"""
        assert sample_action_config.type == "example_interfaces/action/Fibonacci"
        assert sample_action_config.name == "/fibonacci"
        assert sample_action_config.process_timeout == 30.0
        assert sample_action_config.send_goal_timeout == 10.0
        assert sample_action_config.action_cancel_timeout == 5.0


class TestQoSProfiles:
    """Test QoSProfiles functionality"""

    def test_qos_default_values(self):
        """Test QoS profile default values"""
        qos = QoSProfiles()

        assert qos.depth == 10
        assert qos.reliability == QoSReliability.RELIABLE
        assert qos.durability == QoSDurability.VOLATILE

    def test_qos_custom_values(self, sample_qos_best_effort):
        """Test QoS profile with custom values"""
        assert sample_qos_best_effort.depth == 5
        assert sample_qos_best_effort.reliability == QoSReliability.BEST_EFFORT
        assert sample_qos_best_effort.durability == QoSDurability.TRANSIENT_LOCAL

    def test_qos_depth_validation(self):
        """Test QoS depth validation"""
        with pytest.raises(ValueError):
            QoSProfiles(depth=0)

        with pytest.raises(ValueError):
            QoSProfiles(depth=-1)


class TestTopicConfigs:
    """Test SubscriberConfig and PublisherConfig"""

    def test_subscriber_config_with_qos(
        self, sample_subscriber_config, sample_qos_best_effort
    ):
        """Test subscriber configuration with QoS"""
        assert sample_subscriber_config.type == "std_msgs/msg/String"
        assert sample_subscriber_config.name == "/chatter"
        assert sample_subscriber_config.qos_profiles == sample_qos_best_effort

    def test_publisher_config_with_qos(
        self, sample_publisher_config, sample_qos_reliable
    ):
        """Test publisher configuration with QoS"""
        assert sample_publisher_config.type == "std_msgs/msg/String"
        assert sample_publisher_config.name == "/chatter"
        assert sample_publisher_config.qos_profiles == sample_qos_reliable

    def test_topic_config_without_qos(self):
        """Test topic configuration without QoS profiles"""
        sub_config = SubscriberConfig(type="std_msgs/msg/String", name="/chatter")
        pub_config = PublisherConfig(type="std_msgs/msg/String", name="/chatter")

        assert sub_config.qos_profiles is None
        assert pub_config.qos_profiles is None


class TestROSConfig:
    """Test complete ROSConfig functionality"""

    def test_empty_ros_config(self):
        """Test empty ROS configuration initialization"""
        config = ROSConfig()

        assert config.services == {}
        assert config.actions == {}
        assert config.subscribers == {}
        assert config.publishers == {}

    def test_complete_ros_config_fixture(self, complete_ros_config):
        """Test complete ROS configuration from fixture"""
        assert "add_two_ints" in complete_ros_config.services
        assert "fibonacci" in complete_ros_config.actions
        assert "chatter" in complete_ros_config.subscribers
        assert "chatter" in complete_ros_config.publishers

    def test_ros_config_with_partial_data(
        self, sample_service_config, sample_action_config
    ):
        """Test ROS config with only some component types"""
        config = ROSConfig(
            services={"test_service": sample_service_config},
            actions={"test_action": sample_action_config},
        )

        assert len(config.services) == 1
        assert len(config.actions) == 1
        assert len(config.subscribers) == 0
        assert len(config.publishers) == 0


class TestLoadROSConfig:
    """Test configuration loading from files"""

    def test_load_complete_config(self, sample_config_dict, temp_yaml_file):
        """Test loading complete configuration from file with full validation"""
        config_file = temp_yaml_file(sample_config_dict, "sample.yaml")
        config = load_ros_config(config_file)

        assert isinstance(config, ROSConfig)
        assert "add_two_ints" in config.services
        assert "fibonacci" in config.actions
        assert "chatter" in config.subscribers
        assert "chatter" in config.publishers

        # Verify service configuration details
        service = config.services["add_two_ints"]
        assert service.type == "example_interfaces/srv/AddTwoInts"
        assert service.name == "/add_two_ints"
        assert service.process_timeout == 5.0
        assert service.wait_for_server is True
        assert service.wait_for_server_timeout == 2.0

        # Verify action configuration details
        action = config.actions["fibonacci"]
        assert action.type == "example_interfaces/action/Fibonacci"
        assert action.name == "/fibonacci"
        assert action.process_timeout == 30.0
        assert action.send_goal_timeout == 3.0
        assert action.action_cancel_timeout == 5.0

        # Verify subscriber configuration
        subscriber = config.subscribers["chatter"]
        assert subscriber.type == "std_msgs/msg/String"
        assert subscriber.name == "/chatter"
        assert subscriber.qos_profiles is not None
        assert subscriber.qos_profiles.depth == 5
        assert subscriber.qos_profiles.reliability == QoSReliability.BEST_EFFORT

        # Verify publisher configuration
        publisher = config.publishers["chatter"]
        assert publisher.type == "std_msgs/msg/String"
        assert publisher.name == "/chatter"
        assert publisher.qos_profiles is not None
        assert publisher.qos_profiles.depth == 10
        assert publisher.qos_profiles.reliability == QoSReliability.RELIABLE

    def test_load_nonexistent_file(self):
        """Test error handling for nonexistent files"""
        with pytest.raises(FileNotFoundError):
            load_ros_config("/nonexistent/config.yaml")

    def test_load_config_missing_ros_section(self, empty_config_dict, temp_yaml_file):
        """Test loading config without 'ros' section"""
        config_file = temp_yaml_file(empty_config_dict, "empty.yaml")

        config = load_ros_config(config_file)

        assert isinstance(config, ROSConfig)
        assert len(config.services) == 0
        assert len(config.actions) == 0

    def test_load_config_with_validation_errors(
        self, invalid_config_dict, temp_yaml_file
    ):
        """Test handling of configuration validation errors"""
        config_file = temp_yaml_file(invalid_config_dict, "invalid.yaml")

        # This should not raise during loading, but during type resolution
        config = load_ros_config(config_file)
        assert "bad_service" in config.services

        # Verify the invalid service was loaded
        bad_service = config.services["bad_service"]
        assert bad_service.type == "invalid/format"
        assert bad_service.name == "/bad_service"

        # Attempting to resolve the type should raise an error
        with pytest.raises(ValueError, match="Invalid ROS type format"):
            bad_service.resolve_type_class()
