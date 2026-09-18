"""ROS Manager - Singleton for ROS Subsystem Management

This module provides a thread-safe singleton that manages the entire ROS subsystem
in a background thread, handling service/action clients, node lifecycle, and
communication with the Dora framework.

Key Features:
- Thread-safe singleton pattern
- Background ROS executor thread
- Centralized service and action client management
- Automatic cleanup and resource management
"""

import time
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rosidl_runtime_py import message_to_ordereddict
from typing import Optional, Any, Dict, List, Tuple
from loguru import logger
from pathlib import Path

from .action_manager import ActionManager
from .service_manager import ServiceManager
from .topic_manager import TopicManager
from .config_schema import load_ros_config
from .msg_queue import BoundedROSMessageQueue


DEFAULT_CONFIG = Path(__file__).parent / "ros_config.yaml"


class ROSManager:
    _instance: Optional["ROSManager"] = None
    _lock = threading.Lock()

    def __new__(cls):
        """Thread-safe singleton constructor"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the ROS manager singleton instance"""
        # Only initialize once
        if hasattr(self, "_initialized"):
            return

        self._initialized = True

        # ROS components
        self._ros_node: Optional[Node] = None
        self._executor: Optional[MultiThreadedExecutor] = None
        self._action_manager: Optional[ActionManager] = None
        self._service_manager: Optional[ServiceManager] = None
        self._topic_manager: Optional[TopicManager] = None
        self._msg_queue: Optional[BoundedROSMessageQueue] = None

        # Thread management
        self._ros_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._ready_event = threading.Event()
        self._init_lock = threading.Lock()

        logger.debug("ROSManager singleton created")

    @staticmethod
    def to_ros_msg(msg_class, data: dict):
        """Convert dictionary to ROS message instance

        Args:
            msg_class: The ROS message class to instantiate
            data: Dictionary with keys matching the message fields

        Returns:
            An instance of msg_class populated with data

        Example:
            goal_data = {"pose": {"position": {"x": 1.0, "y": 2.0}}}
            goal_msg = ROSManager.to_ros_msg(NavigateToPose.Goal, goal_data)
        """
        msg = msg_class()

        for field_name, value in data.items():
            if not hasattr(msg, field_name) or not value:
                continue  # ignore extra keys and empty value

            attr = getattr(msg, field_name)

            # Handle nested message types
            if hasattr(attr, "__class__") and hasattr(attr, "__slots__"):
                setattr(msg, field_name, ROSManager.to_ros_msg(attr.__class__, value))
            else:
                setattr(msg, field_name, value)

        return msg

    def initialize_and_spin(
        self,
        *,
        config_path: str = DEFAULT_CONFIG,
        msg_queue_size: int = 100,
    ) -> bool:
        """Initialize ROS components and start the background executor thread

        Sets up ROS node, service/action managers, and starts a dedicated
        background thread for the ROS executor.

        Args:
            config_path: Path to ROS client configuration YAML file
            msg_queue_size: ROS message queue size, defaults to 100

        Returns:
            True if initialization succeeded, False otherwise
        """
        with self._init_lock:
            if self._ros_thread and self._ros_thread.is_alive():
                logger.warning("ROSManager already initialized and running")
                return True

            try:
                # Initialize ROS context
                rclpy.init()
                self._ros_node = Node("ros_manager_node")

                # Load configuration and create managers
                ros_configs = load_ros_config(config_path)
                self._action_manager = ActionManager(ros_configs.actions)
                self._service_manager = ServiceManager(ros_configs.services)
                self._topic_manager = TopicManager(
                    ros_configs.subscribers, ros_configs.publishers
                )

                # Create message queue
                self._msg_queue = BoundedROSMessageQueue(maxsize=msg_queue_size)

                # Initialize all clients in main thread
                self._action_manager.initialize_clients(self._ros_node)
                self._service_manager.initialize_clients(self._ros_node)

                # Set topic callback and initialize topic manager
                self._topic_manager.set_callback(self._msg_queue.push)
                self._topic_manager.initialize_subscribers(self._ros_node)
                self._topic_manager.initialize_publishers(self._ros_node)

                # Create multithreaded executor
                self._executor = MultiThreadedExecutor()
                self._executor.add_node(self._ros_node)

                # Start dedicated ROS thread
                self._ros_thread = threading.Thread(
                    target=self._spin,
                    daemon=True,
                    name="ros_spin_thread",
                )
                self._ros_thread.start()

                # Signal that initialization is complete
                self._ready_event.set()

                logger.info("ROSManager initialized and started successfully")
                return True

            except Exception as e:
                logger.error(f"Failed to initialize ROSManager: {e}")
                return False

    def _spin(self):
        """Background thread that runs the ROS executor

        Continuously spins the ROS executor with periodic shutdown checks,
        handling all ROS callbacks and communications.
        """
        logger.info("ROS spin thread started")

        try:
            while not self._shutdown_event.is_set():
                try:
                    # Spin once with timeout to allow shutdown checking
                    self._executor.spin_once(timeout_sec=0.1)
                except Exception as e:
                    if not self._shutdown_event.is_set():
                        logger.error(f"Error in ROS executor: {e}")
                        time.sleep(0.1)  # prevent busy logging
                        continue

        except Exception as e:
            logger.error(f"Error in ROS spin thread: {e}")

        logger.info("ROS spin thread finished")

    def _cleanup_ros_components(self):
        """Clean up ROS components safely

        Shuts down managers, executor, destroys node, and cleans up ROS resources.
        """
        try:
            # Shutdown managers
            if self._action_manager:
                self._action_manager.shutdown()

            if self._service_manager:
                self._service_manager.shutdown()

            if self._topic_manager:
                self._topic_manager.shutdown()

            # Shutdown executor
            if self._executor:
                self._executor.shutdown()

            # Destroy ROS node
            if self._ros_node:
                self._ros_node.destroy_node()

            # Shutdown ROS context
            if rclpy.ok():
                rclpy.shutdown()

            logger.info("ROS components cleanup completed")

        except Exception as e:
            logger.error(f"Error during ROS cleanup: {e}")

    def shutdown(self):
        """Shutdown the ROS manager and clean up all resources

        Terminates the background thread, cleans up ROS components,
        and resets the singleton state.
        """
        logger.debug("Shutting down ROSManager...")

        with self._init_lock:
            # Signal shutdown to background thread
            self._shutdown_event.set()
            self._ready_event.clear()

            # Wait for ROS executor thread to finish
            if self._ros_thread and self._ros_thread.is_alive():
                logger.debug("Waiting for ROS executor thread to finish...")
                self._ros_thread.join(timeout=10.0)  # FIXME: hardcode timeout

                if self._ros_thread.is_alive():
                    logger.warning("ROS executor thread did not finish gracefully")

            # Clean up ROS components
            self._cleanup_ros_components()

            # Reset singleton state
            self._ros_node = None
            self._executor = None
            self._action_manager = None
            self._service_manager = None
            self._topic_manager = None
            self._ros_thread = None

            logger.info("ROSManager shutdown completed")

    def is_ready(self) -> bool:
        """Check if the ROS manager is ready for service/action calls

        Returns:
            True if ROS manager is initialized and running, False otherwise
        """
        return self._ready_event.is_set() and not self._shutdown_event.is_set()

    async def call_action(self, action_method: str, goal_data: Dict[str, Any]) -> Any:
        """Execute a ROS action call

        Args:
            action_method: Action method name from configuration
            goal_data: Dictionary containing goal data

        Returns:
            Action result as ordered dictionary

        Raises:
            RuntimeError: If ROS manager is not ready
            ValueError: If action method is not configured
        """
        if not self.is_ready():
            raise RuntimeError("ROSManager not ready")

        try:
            # Get action configuration
            config = self._action_manager.action_configs.get(action_method)
            if not config:
                raise ValueError(f"Action method '{action_method}' not configured")

            # Convert goal data to ROS message
            goal_msg = ROSManager.to_ros_msg(config.type_class.Goal, goal_data)

            # Execute action call through manager
            result = await self._action_manager.call_action(action_method, goal_msg)
            return message_to_ordereddict(result)

        except Exception as e:
            logger.error(f"Error calling action {action_method}: {e}")
            raise

    async def call_service(
        self, service_method: str, request_data: Dict[str, Any]
    ) -> Any:
        """Execute a ROS service call

        Args:
            service_method: Service method name from configuration
            request_data: Dictionary containing request data

        Returns:
            Service response as ordered dictionary

        Raises:
            RuntimeError: If ROS manager is not ready
            ValueError: If service method is not configured
        """
        if not self.is_ready():
            raise RuntimeError("ROSManager not ready")

        try:
            # Get service configuration
            config = self._service_manager.service_configs.get(service_method)
            if not config:
                raise ValueError(f"Service method '{service_method}' not configured")

            # Convert request data to ROS message
            request_msg = ROSManager.to_ros_msg(config.type_class.Request, request_data)

            # Execute service call through manager
            result = await self._service_manager.call_service(
                service_method, request_msg
            )
            return message_to_ordereddict(result)

        except Exception as e:
            logger.error(f"Error calling service {service_method}: {e}")
            raise

    async def cancel_action(self, action_method: str) -> bool:
        """Cancel an active ROS action

        Args:
            action_method: Action method name from configuration

        Returns:
            True if cancellation succeeded, False otherwise
        """
        if not self.is_ready():
            logger.error("ROSManager not ready")
            return False

        # Execute action cancellation through manager
        return await self._action_manager.cancel_action(action_method)

    def publish_topic(self, topic_name: str, message_data: Dict[str, Any]):
        """Publish a message to a ROS topic

        Args:
            topic_name: Topic name from configuration
            message_data: Dictionary containing message data

        Raises:
            RuntimeError: If ROS manager is not ready
            ValueError: If topic is not configured
        """
        if not self.is_ready():
            raise RuntimeError("ROSManager not ready")

        try:
            # Get publisher configuration
            config = self._topic_manager.publisher_configs.get(topic_name)
            if not config:
                raise ValueError(f"Publisher topic '{topic_name}' not configured")

            # Convert message data to ROS message
            ros_msg = ROSManager.to_ros_msg(config.type_class, message_data)

            # Publish through topic manager
            self._topic_manager.publish(topic_name, ros_msg)

        except Exception as e:
            logger.error(f"Error publishing to topic {topic_name}: {e}")
            raise

    def get_ros_messages(
        self, max_items: Optional[int] = None
    ) -> List[Tuple[str, str]]:
        """Get ROS messages from the queue

        Args:
            max_items: Maximum number of messages to get. If None, get all.

        Returns:
            List of (topic, message) tuples
        """
        if not self.is_ready() or self._msg_queue is None:
            return []

        return self._msg_queue.pop(max_items)

    def get_available_actions(self) -> List[str]:
        """Get all available action method names

        Returns:
            List of available action method names
        """
        if not self.is_ready() or self._action_manager is None:
            return []

        return list(self._action_manager.action_clients.keys())

    def get_available_services(self) -> List[str]:
        """Get all available service method names

        Returns:
            List of available service method names
        """
        if not self.is_ready() or self._service_manager is None:
            return []

        return list(self._service_manager.service_clients.keys())

    def get_available_topics(self) -> Dict[str, List[str]]:
        """Get all available topics categorized by type

        Returns:
            Dictionary with 'subscribers' and 'publishers' lists
        """
        if not self.is_ready() or self._topic_manager is None:
            return {"subscribers": [], "publishers": []}

        return {
            "subscribers": list(self._topic_manager.subscriptions.keys()),
            "publishers": list(self._topic_manager.publishers.keys()),
        }

    def health_check(self) -> dict:
        """Get ROS manager health status"""
        return {
            "is_ready": self.is_ready(),
            "queue_stats": self._msg_queue.get_stats() if self._msg_queue else None,
            "ros_node_okay": self._ros_node and self._ros_node.context.ok(),
            "ros_thread_alive": self._ros_thread and self._ros_thread.is_alive(),
            "shutdown_requested": self._shutdown_event.is_set(),
            "available_actions": self.get_available_actions(),
            "available_services": self.get_available_services(),
            "available_topics": self.get_available_topics(),
        }

    def __del__(self):
        """Destructor - perform cleanup as last resort

        Ensures proper cleanup if shutdown() wasn't called explicitly.
        """
        if (
            hasattr(self, "_ros_thread")
            and self._ros_thread
            and self._ros_thread.is_alive()
        ):
            logger.warning("ROSManager destroyed without shutdown, cleaning up...")
            self.shutdown()
