"""ROS2 Integration Module

This module provides a bridge between ROS2 system and the Dora framework,
enabling seamless integration of robotics operations in a hybrid architecture.

Key Components:
- ROSConfig: Configuration schemas for ROS services, actions, and topics
- ROSManager: Singleton manager for the entire ROS subsystem
"""

from .config_schema import ROSConfig
from .ros_manager import ROSManager

__all__ = [
    "ROSConfig",
    "ROSManager",
]
