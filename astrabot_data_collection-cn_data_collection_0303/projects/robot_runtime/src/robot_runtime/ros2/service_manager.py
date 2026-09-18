"""ROS Service Manager

Manages ROS service clients with
error handling, timeout management,
and service availability checking.
"""

import asyncio
from rclpy.node import Node
from rclpy.client import Client
from rclpy.callback_groups import ReentrantCallbackGroup
from typing import Dict, Any
from loguru import logger

from .config_schema import ServiceConfig


class ServiceManager:
    def __init__(self, service_configs: Dict[str, ServiceConfig]):
        self.service_configs = service_configs
        self.service_clients: Dict[str, Client] = {}
        self.callback_group = ReentrantCallbackGroup()

    def initialize_clients(self, node: Node):
        """Initialize all configured ROS service clients"""
        for method, config in self.service_configs.items():
            self._add_service_client(node, method, config)

        logger.info(f"Initialized {len(self.service_clients)} service clients")

    def _add_service_client(self, node: Node, method: str, config: ServiceConfig):
        """Create and configure a single service client"""
        try:
            # Resolve type and create client
            client = node.create_client(
                srv_type=config.type_class,
                srv_name=config.name,
                callback_group=self.callback_group,
            )
            logger.debug(f"Successfully created service client for '{config.name}'")
            self.service_clients[method] = client

            # Wait for server availability
            if config.wait_for_server:
                is_available = client.wait_for_service(
                    timeout_sec=config.wait_for_server_timeout
                )
                if not is_available:
                    logger.warning(
                        f"Service server '{config.name}' not available "
                        f"after {config.wait_for_server_timeout}s timeout. "
                        f"Service calls may fail."
                    )
                else:
                    logger.info(f"Service server '{config.name}' is ready")

        except Exception as e:
            logger.error(f"Failed to create service client '{config.name}': {e}")
            self.service_clients.pop(method, None)

    async def call_service(self, service_method: str, request_msg) -> Any:
        """Call ROS service

        Args:
            service_method: ROS service method name
            request_msg: ROS service request message

        Returns:
            ROS service response message

        Raises:
            ValueError: If service is not unavailable
            asyncio.TimeoutError: If service call times out
            RuntimeError: For other service call failures
        """
        # Validate service availability
        config = self.service_configs.get(service_method)
        client = self.service_clients.get(service_method)
        if not config or not client:
            raise ValueError(f"Service method '{service_method}' not available")

        # Check if service server is ready
        if not client.service_is_ready():
            raise RuntimeError(f"Service '{config.name}' is not ready")

        try:
            # Make async service call
            future = client.call_async(request_msg)
            response = await asyncio.wait_for(future, timeout=config.process_timeout)
            logger.debug(f"Successfully received response from service '{config.name}'")
            return response

        except asyncio.TimeoutError:
            raise asyncio.TimeoutError(
                f"Service '{config.name}' timed out after {config.process_timeout}s"
            )
        except Exception as e:
            raise RuntimeError(f"Service call to '{config.name}' failed: {e}")

    def shutdown(self):
        """Clean shutdown of all service clients"""
        for service_method, client in self.service_clients.items():
            try:
                client.destroy()
            except Exception as e:
                logger.error(f"Error destroying service client '{service_method}': {e}")

        self.service_clients.clear()
        logger.info("Service manager shutdown complete")
