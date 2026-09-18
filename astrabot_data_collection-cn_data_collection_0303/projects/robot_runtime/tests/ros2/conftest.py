"""Pytest fixtures for ros2 tests"""

import pytest
import yaml
from pathlib import Path
from typing import Dict, Any

from robot_runtime.ros2.config_schema import (
    ServiceConfig,
    ActionConfig,
    SubscriberConfig,
    PublisherConfig,
    QoSProfiles,
    QoSReliability,
    QoSDurability,
    ROSConfig,
)


@pytest.fixture(scope="session")
def test_data_dir():
    """Path to test data directory"""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_service_config():
    """Sample service configuration for testing"""
    return ServiceConfig(
        type="example_interfaces/srv/AddTwoInts",
        name="/add_two_ints",
        process_timeout=5.0,
        wait_for_server=True,
        wait_for_server_timeout=2.0,
    )


@pytest.fixture
def sample_action_config():
    """Sample action configuration using Fibonacci"""
    return ActionConfig(
        type="example_interfaces/action/Fibonacci",
        name="/fibonacci",
        process_timeout=30.0,
        send_goal_timeout=10.0,
        action_cancel_timeout=5.0,
    )


@pytest.fixture
def fast_service_config():
    """Fast service configuration for timeout testing"""
    return ServiceConfig(
        type="example_interfaces/srv/AddTwoInts",
        name="/fast_service",
        process_timeout=0.5,
        wait_for_server=True,
        wait_for_server_timeout=0.2,
    )


@pytest.fixture
def fast_action_config():
    """Fast action configuration for timeout testing"""
    return ActionConfig(
        type="example_interfaces/action/Fibonacci",
        name="/fast_action",
        process_timeout=0.5,
        send_goal_timeout=0.2,
        action_cancel_timeout=0.2,
    )


@pytest.fixture
def sample_qos_reliable():
    """Sample reliable QoS configuration"""
    return QoSProfiles(
        depth=10,
        reliability=QoSReliability.RELIABLE,
        durability=QoSDurability.VOLATILE,
    )


@pytest.fixture
def sample_qos_best_effort():
    """Sample best effort QoS configuration"""
    return QoSProfiles(
        depth=5,
        reliability=QoSReliability.BEST_EFFORT,
        durability=QoSDurability.TRANSIENT_LOCAL,
    )


@pytest.fixture
def sample_subscriber_config(sample_qos_best_effort):
    """Sample subscriber configuration"""
    return SubscriberConfig(
        type="std_msgs/msg/String",
        name="/chatter",
        qos_profiles=sample_qos_best_effort,
    )


@pytest.fixture
def sample_publisher_config(sample_qos_reliable):
    """Sample publisher configuration"""
    return PublisherConfig(
        type="std_msgs/msg/String",
        name="/chatter",
        qos_profiles=sample_qos_reliable,
    )


@pytest.fixture
def complete_ros_config(
    sample_service_config,
    sample_action_config,
    sample_subscriber_config,
    sample_publisher_config,
):
    """Complete ROS configuration with all component types"""
    return ROSConfig(
        services={"add_two_ints": sample_service_config},
        actions={"fibonacci": sample_action_config},
        subscribers={"chatter": sample_subscriber_config},
        publishers={"chatter": sample_publisher_config},
    )


@pytest.fixture(scope="module")
def sample_config_dict() -> Dict[str, Any]:
    """Sample configuration dictionary for YAML serialization"""
    return {
        "ros": {
            "services": {
                "add_two_ints": {
                    "type": "example_interfaces/srv/AddTwoInts",
                    "name": "/add_two_ints",
                    "process_timeout": 5.0,
                    "wait_for_server": True,
                    "wait_for_server_timeout": 2.0,
                }
            },
            "actions": {
                "fibonacci": {
                    "type": "example_interfaces/action/Fibonacci",
                    "name": "/fibonacci",
                    "send_goal_timeout": 3.0,
                    "action_cancel_timeout": 5.0,
                    "process_timeout": 30.0,
                }
            },
            "subscribers": {
                "chatter": {
                    "type": "std_msgs/msg/String",
                    "name": "/chatter",
                    "qos_profiles": {
                        "depth": 5,
                        "reliability": 2,  # BEST_EFFORT
                        "durability": 2,  # VOLATILE
                    },
                }
            },
            "publishers": {
                "chatter": {
                    "type": "std_msgs/msg/String",
                    "name": "/chatter",
                    "qos_profiles": {
                        "depth": 10,
                        "reliability": 1,  # RELIABLE
                        "durability": 2,  # VOLATILE
                    },
                }
            },
        }
    }


@pytest.fixture(scope="function")
def temp_yaml_file(tmp_path):
    """Generator for creating temporary YAML files (function scope)"""

    def _create_temp_yaml(
        config_dict: Dict[str, Any], filename: str = "config.yaml"
    ) -> str:
        """Create a temporary YAML file with given config"""
        config_file = tmp_path / filename
        with open(config_file, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        return str(config_file)

    return _create_temp_yaml


@pytest.fixture(scope="module")
def temp_yaml_file_mod(tmp_path_factory):
    """Generator for creating temporary YAML files (module scope)"""

    def _create_temp_yaml(
        config_dict: Dict[str, Any], filename: str = "config.yaml"
    ) -> str:
        """Create a temporary YAML file with given config"""
        tmp_path = tmp_path_factory.mktemp("yaml")
        config_file = tmp_path / filename
        with open(config_file, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        return str(config_file)

    return _create_temp_yaml


@pytest.fixture
def invalid_config_dict():
    """Invalid configuration for error testing"""
    return {
        "ros": {
            "services": {
                "bad_service": {
                    "type": "invalid/format",
                    "name": "/bad_service",
                }
            }
        }
    }


@pytest.fixture
def empty_config_dict():
    """Empty configuration dictionary"""
    return {"other_section": {"key": "value"}}


@pytest.fixture
def mock_logger(mocker):
    """Centralized logger mock for error messages only"""

    def _mock_logger(module_name):
        mock_logger_instance = mocker.patch(f"robot_runtime.ros2.{module_name}.logger")
        mock_logger_instance.error = mocker.Mock()  # Only mock error level
        return mock_logger_instance

    return _mock_logger


@pytest.fixture
def mock_import_module(mocker):
    """Centralized mock for importlib.import_module"""
    return mocker.patch("robot_runtime.ros2.config_schema.importlib.import_module")


@pytest.fixture
def mock_msg_to_dict(mocker):
    """Centralized mock for message_to_ordereddict"""
    return mocker.patch("robot_runtime.ros2.topic_manager.message_to_ordereddict")


@pytest.fixture
def mock_action_client(mocker):
    """Centralized mock for ActionClient class"""
    return mocker.patch("robot_runtime.ros2.action_manager.ActionClient")


@pytest.fixture
def mock_node(mocker):
    """Centralized mock ROS node"""
    mock_node = mocker.Mock()
    mock_node.create_client = mocker.Mock()
    mock_node.create_subscription = mocker.Mock()
    mock_node.create_publisher = mocker.Mock()
    return mock_node
