"""ROS Action Manager

Manages ROS action clients with
error handling, timeout management,
and goal tracking with cancellation.
"""

import asyncio
import threading
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from typing import Dict, Any
from loguru import logger

from .config_schema import ActionConfig


class ActionManager:
    def __init__(self, action_configs: Dict[str, ActionConfig]):
        self.action_configs = action_configs
        self.action_clients: Dict[str, ActionClient] = {}
        self.callback_group = ReentrantCallbackGroup()
        self.goal_handles: Dict[str, ClientGoalHandle] = {}
        self.goal_lock = threading.Lock()

    def initialize_clients(self, node: Node):
        """Initialize all configured ROS action clients"""
        for method, config in self.action_configs.items():
            self._add_action_client(node, method, config)

        logger.info(f"Initialized {len(self.action_clients)} action clients")

    def _add_action_client(self, node: Node, method: str, config: ActionConfig):
        """Create and configure a single action client"""
        try:
            # Resolve type and create client
            client = ActionClient(
                node=node,
                action_type=config.type_class,
                action_name=config.name,
                callback_group=self.callback_group,
            )
            logger.debug(f"Successfully created action client for '{config.name}'")
            self.action_clients[method] = client

            # Wait for server availability
            if config.wait_for_server:
                is_available = client.wait_for_server(
                    timeout_sec=config.wait_for_server_timeout
                )
                if not is_available:
                    logger.warning(
                        f"Action server '{config.name}' not available "
                        f"after {config.wait_for_server_timeout}s timeout. "
                        f"Action calls may fail."
                    )
                else:
                    logger.info(f"Action server '{config.name}' is ready")

        except Exception as e:
            logger.error(f"Failed to create action client '{config.name}': {e}")
            self.action_clients.pop(method, None)

    async def call_action(self, action_method: str, goal_msg) -> Any:
        """Call ROS action

        Args:
            action_method: ROS action method name
            goal_msg: ROS action goal message

        Returns:
            ROS action result message

        Raises:
            ValueError: If action is not unavailable
            asyncio.TimeoutError: If action times out
            RuntimeError: For other action failures
        """
        # Validate action availability
        config = self.action_configs.get(action_method)
        client = self.action_clients.get(action_method)
        if not config or not client:
            raise ValueError(f"Action method '{action_method}' not available")

        try:
            # Send goal async
            goal_future = client.send_goal_async(goal_msg)
            goal_handle: ClientGoalHandle = await asyncio.wait_for(
                goal_future, timeout=config.send_goal_timeout
            )

            # Check goal acceptance
            if not goal_handle.accepted:
                raise RuntimeError(f"Goal rejected by action server '{config.name}'")

            # Store goal handle for cancellation
            with self.goal_lock:
                self.goal_handles[action_method] = goal_handle

        except asyncio.TimeoutError:
            raise asyncio.TimeoutError(
                f"Send goal to '{config.name}' timed out after {config.send_goal_timeout}s"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to send goal to '{config.name}': {e}")

        try:
            # Wait for result
            result_future = goal_handle.get_result_async()
            result = await asyncio.wait_for(
                result_future, timeout=config.process_timeout
            )
            logger.debug(f"Successfully received result from action '{config.name}'")

            # Clean up goal handle on success
            with self.goal_lock:
                self.goal_handles.pop(action_method, None)

            return result

        except asyncio.TimeoutError:
            await self.cancel_action(action_method)
            raise asyncio.TimeoutError(
                f"Action '{config.name}' timed out after {config.process_timeout}s"
            )
        except Exception as e:
            await self.cancel_action(action_method)
            raise RuntimeError(f"Action call to '{config.name}' failed: {e}")

    async def cancel_action(self, action_method: str) -> bool:
        """Cancel ROS action goal

        Args:
            action_method: ROS action method name

        Returns:
            True if cancellation succeeded, False otherwise
        """
        # Validate action cancellability
        config = self.action_configs.get(action_method)
        handle = self.goal_handles.get(action_method)
        if not config or not handle:
            logger.warning(f"Action method '{action_method}' not cancellable")
            return False

        try:
            cancel_future = handle.cancel_goal_async()
            await asyncio.wait_for(cancel_future, timeout=config.action_cancel_timeout)
            logger.debug(f"Successfully cancelled action goal for '{config.name}'")
            return True

        except asyncio.TimeoutError:
            logger.error(
                f"Cancel goal for '{config.name}' timed out after {config.action_cancel_timeout}s"
            )
            return False
        except Exception as e:
            logger.error(f"Failed to cancel goal for '{config.name}': {e}")
            return False
        finally:
            with self.goal_lock:
                self.goal_handles.pop(action_method, None)

    def shutdown(self):
        """Clean shutdown of all action clients"""
        # Log any pending goals
        with self.goal_lock:
            if self.goal_handles:
                pending_goals = list(self.goal_handles.keys())
                logger.warning(
                    f"Shutting down with {len(pending_goals)} pending goals: {pending_goals}"
                )

            self.goal_handles.clear()

        # Shutdown action clients
        for action_method, client in self.action_clients.items():
            try:
                client.destroy()
            except Exception as e:
                logger.error(f"Error destroying action client '{action_method}': {e}")

        self.action_clients.clear()
        logger.info("Action manager shutdown complete")
