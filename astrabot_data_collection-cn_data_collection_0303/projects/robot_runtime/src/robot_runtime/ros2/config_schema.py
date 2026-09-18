"""Configuration schemas for ROS service and action clients

This module provides Pydantic models for configuring ROS2 service and action clients,
including dynamic type resolution, timeout settings, and validation logic.
"""

from pydantic import BaseModel, Field
from typing import Any, Optional, Dict
from loguru import logger
from enum import IntEnum
import importlib
import yaml

# ============================================================================
# Base Config Models
# ============================================================================


class ROSTypeBase(BaseModel):
    """Mixin for ROS type resolution - provides type field and class access"""

    type: str = Field(description="ROS type ['package/category/TypeName']")
    _type_class: Optional[Any] = None

    def resolve_type_class(self) -> Any:
        """Dynamically import and cache the ROS type class"""
        # Check if already cached
        if self._type_class is not None:
            return self._type_class

        try:
            # Parse ROS type format: 'package/category/TypeName'
            parts = self.type.split("/")
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid ROS type format: {self.type}. "
                    f"Expected 'package/category/TypeName'"
                )

            # Construct full module name with category suffix
            package_name, category, class_name = parts
            full_module_name = f"{package_name}.{category}"

            # Dynamically import and cache the type class
            module = importlib.import_module(full_module_name)
            self._type_class = getattr(module, class_name)

            logger.debug(f"Successfully resolved: {self.type} -> {self._type_class}")
            return self._type_class

        except ImportError as e:
            logger.error(f"Failed to import type {self.type}: {e}")
            raise
        except Exception as e:
            raise ValueError(f"Cannot resolve type {self.type}: {e}")

    @property
    def type_class(self) -> Any:
        """Lazy property for type class access"""
        return self.resolve_type_class()


class ROSClientConfig(ROSTypeBase):
    """Base configuration for ROS service and action clients

    Provides common fields for timeout settings and server availability checking.
    """

    name: str = Field(description="ROS service/action name")
    process_timeout: float = Field(
        default=10.0, description="Processing timeout in seconds"
    )
    wait_for_server: bool = Field(
        default=True, description="Wait for server availability"
    )
    wait_for_server_timeout: float = Field(
        default=1.0, description="Timeout for waiting for server"
    )


class TopicConfig(ROSTypeBase):
    """Base configuration for ROS topics

    Provides common fields for topic name and QoS settings.
    """

    name: str = Field(description="ROS topic name")
    qos_profiles: Optional["QoSProfiles"] = Field(
        default=None, description="QoS settings for the topic"
    )


# ============================================================================
# Derived Config Classes
# ============================================================================


class ServiceConfig(ROSClientConfig):
    """Configuration specific to ROS service clients"""

    pass


class ActionConfig(ROSClientConfig):
    """Configuration specific to ROS action clients"""

    send_goal_timeout: float = Field(
        default=5.0, description="Timeout for sending action goals"
    )
    action_cancel_timeout: float = Field(
        default=5.0, description="Timeout for cancelling action goals"
    )


class SubscriberConfig(TopicConfig):
    """Configuration specific to ROS topic subscribers"""

    pass


class PublisherConfig(TopicConfig):
    """Configuration specific to ROS topic publishers"""

    pass


# ============================================================================
# QoS Profile
# ============================================================================


class QoSReliability(IntEnum):
    """QoS reliability policy values - maps to RMW QoS"""

    SYSTEM_DEFAULT = 0
    RELIABLE = 1
    BEST_EFFORT = 2


class QoSDurability(IntEnum):
    """QoS durability policy values - maps to RMW QoS"""

    SYSTEM_DEFAULT = 0
    TRANSIENT_LOCAL = 1
    VOLATILE = 2


class QoSProfiles(BaseModel):
    """QoS profile that maps directly to ROS2 QoS settings"""

    depth: int = Field(default=10, ge=1, description="Queue size for message buffering")
    reliability: QoSReliability = Field(
        default=QoSReliability.RELIABLE, description="Message delivery reliability"
    )
    durability: QoSDurability = Field(
        default=QoSDurability.VOLATILE, description="Message persistence policy"
    )

    def to_ros_qos(self):
        """Convert to actual ROS2 QoSProfile object"""
        try:
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

            reliability_map = {
                QoSReliability.SYSTEM_DEFAULT: ReliabilityPolicy.SYSTEM_DEFAULT,
                QoSReliability.RELIABLE: ReliabilityPolicy.RELIABLE,
                QoSReliability.BEST_EFFORT: ReliabilityPolicy.BEST_EFFORT,
            }

            durability_map = {
                QoSDurability.SYSTEM_DEFAULT: DurabilityPolicy.SYSTEM_DEFAULT,
                QoSDurability.TRANSIENT_LOCAL: DurabilityPolicy.TRANSIENT_LOCAL,
                QoSDurability.VOLATILE: DurabilityPolicy.VOLATILE,
            }

            return QoSProfile(
                depth=self.depth,
                reliability=reliability_map[self.reliability],
                durability=durability_map[self.durability],
            )
        except ImportError:
            logger.warning("rclpy not available, cannot create QoSProfile")
            return None


# ============================================================================
# Config Loader
# ============================================================================


class ROSConfig(BaseModel):
    """Complete ROS system configuration

    Provides centralized access to all ROS configuration elements including
    services, actions, publishers, and subscribers.
    """

    services: Dict[str, ServiceConfig] = Field(
        default_factory=dict, description="Service configurations by method name"
    )
    actions: Dict[str, ActionConfig] = Field(
        default_factory=dict, description="Action configurations by method name"
    )
    subscribers: Dict[str, SubscriberConfig] = Field(
        default_factory=dict, description="Subscriber configurations by topic name"
    )
    publishers: Dict[str, PublisherConfig] = Field(
        default_factory=dict, description="Publisher configurations by topic name"
    )


def load_ros_config(config_path: str) -> ROSConfig:
    """Load ROS configuration from YAML file"""
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    ros_dict = config_dict.get("ros")
    if not ros_dict:
        logger.warning(f"'ros' not found in {config_path}")
        return ROSConfig()

    return ROSConfig(**ros_dict)
