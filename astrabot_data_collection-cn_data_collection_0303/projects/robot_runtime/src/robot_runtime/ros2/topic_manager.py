"""ROS Topic Manager

Manages ROS topic subscribers and publishers with
JSON serialization and callback handling.
"""

import json
from typing import Dict, Any, Optional, Protocol
from rclpy.node import Node
from rclpy.subscription import Subscription
from rclpy.publisher import Publisher
from rclpy.callback_groups import ReentrantCallbackGroup
from rosidl_runtime_py import message_to_ordereddict
from loguru import logger

from .config_schema import SubscriberConfig, PublisherConfig


class TopicCallback(Protocol):
    def __call__(self, topic: str, message: str) -> bool: ...


class TopicManager:
    def __init__(
        self,
        subscriber_configs: Dict[str, SubscriberConfig],
        publisher_configs: Dict[str, PublisherConfig],
    ):
        self.subscriber_configs = subscriber_configs
        self.publisher_configs = publisher_configs
        self.subscriptions: Dict[str, Subscription] = {}
        self.publishers: Dict[str, Publisher] = {}
        self.callback_group = ReentrantCallbackGroup()
        self.topic_callback: Optional[TopicCallback] = None

    def set_callback(self, callback: TopicCallback):
        """Set the callback function for processing topic messages"""
        self.topic_callback = callback

    def initialize_subscribers(self, node: Node):
        """Initialize all configured ROS topic subscribers"""
        if not self.topic_callback:
            logger.error("Topic callback must be set before initializing subscribers")
            return

        for topic, config in self.subscriber_configs.items():
            self._add_subscriber(node, topic, config)

        logger.info(f"Initialized {len(self.subscriptions)} topic subscribers")

    def initialize_publishers(self, node: Node):
        """Initialize all configured ROS topic publishers"""
        for topic, config in self.publisher_configs.items():
            self._add_publisher(node, topic, config)

        logger.info(f"Initialized {len(self.publishers)} topic publishers")

    def _add_subscriber(self, node: Node, topic: str, config: SubscriberConfig):
        """Create and configure a single topic subscriber"""
        try:
            # Get QoS profile
            qos_profile = None
            if config.qos_profiles:
                qos_profile = config.qos_profiles.to_ros_qos()

            # Create callback wrapper
            def message_callback(msg):
                self._handle_message(topic, config, msg)

            # Create subscription
            subscription = node.create_subscription(
                msg_type=config.type_class,
                topic=config.name,
                callback=message_callback,
                qos_profile=qos_profile or 10,
                callback_group=self.callback_group,
            )

            self.subscriptions[topic] = subscription
            logger.info(f"Created subscriber for '{config.name}' -> {topic}")

        except Exception as e:
            logger.error(f"Failed to create subscriber '{config.name}': {e}")
            self.subscriptions.pop(topic, None)

    def _add_publisher(self, node: Node, topic: str, config: PublisherConfig):
        """Create and configure a single topic publisher"""
        try:
            # Get QoS profile
            qos_profile = None
            if config.qos_profiles:
                qos_profile = config.qos_profiles.to_ros_qos()

            # Create publisher
            publisher = node.create_publisher(
                msg_type=config.type_class,
                topic=config.name,
                qos_profile=qos_profile or 10,
                callback_group=self.callback_group,
            )

            self.publishers[topic] = publisher
            logger.info(f"Created publisher for '{config.name}' -> {topic}")

        except Exception as e:
            logger.error(f"Failed to create publisher '{config.name}': {e}")
            self.publishers.pop(topic, None)

    def _handle_message(self, topic: str, config: SubscriberConfig, msg: Any):
        """Handle incoming ROS message - convert to JSON and invoke callback"""
        try:
            # Check message type
            if not isinstance(msg, config.type_class):
                raise RuntimeError(
                    f"Message type mismatch for topic '{topic}': "
                    f"expected {config.type_class}, got {type(msg)}"
                )

            # Convert ROS message to JSON
            json_payload = self._message_to_json(msg, topic)

            # Invoke user callback
            success = self.topic_callback(topic, json_payload)

            if not success:
                logger.warning(f"Callback failed for topic '{topic}'")

        except Exception as e:
            logger.error(f"Error handling message from '{topic}': {e}")

    def _message_to_json(self, msg: Any, topic_name: str) -> str:
        """Convert ROS message to JSON string with topic name"""
        try:
            msg_dict = message_to_ordereddict(msg)
            msg_dict["__topic__"] = topic_name

            return json.dumps(msg_dict, separators=(",", ":"))

        except Exception as e:
            logger.error(f"Failed to convert message to JSON: {e}")
            return json.dumps({"__error__": "Failed to convert ROS message"})

    def publish(self, topic: str, msg: Any):
        """Publish a ROS message to a topic

        Args:
            topic: Topic name from configuration
            msg: ROS message instance to publish

        Raises:
            ValueError: If topic is not configured
            RuntimeError: If message type doesn't match
        """
        # Validate topic availability
        config = self.publisher_configs.get(topic)
        publisher = self.publishers.get(topic)
        if not config or not publisher:
            raise ValueError(f"Publisher topic '{topic}' not available")

        try:
            # Check message type
            if not isinstance(msg, config.type_class):
                raise RuntimeError(
                    f"Message type mismatch for topic '{topic}': "
                    f"expected {config.type_class}, got {type(msg)}"
                )

            # Publish message
            publisher.publish(msg)
            logger.debug(f"Published message to topic '{config.name}'")

        except Exception as e:
            logger.error(f"Failed to publish to topic '{topic}': {e}")
            raise

    def shutdown(self):
        """Clean shutdown of all subscriptions and publishers"""
        # Shutdown subscriptions
        for topic, subscription in self.subscriptions.items():
            try:
                subscription.destroy()
            except Exception as e:
                logger.error(f"Error destroying subscription '{topic}': {e}")

        # Shutdown publishers
        for topic, publisher in self.publishers.items():
            try:
                publisher.destroy()
            except Exception as e:
                logger.error(f"Error destroying publisher '{topic}': {e}")

        self.subscriptions.clear()
        self.publishers.clear()
        logger.info("Topic manager shutdown complete")
