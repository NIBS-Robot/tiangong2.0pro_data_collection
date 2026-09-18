"""
NodeExecutor implementation for the Dora runtime system.
"""

import asyncio
import logging
import signal
import inspect
from typing import Optional, Dict, List, Tuple, Union, Literal, Iterable, Callable
from asyncio import Event

from robot_runtime.dora.runtime.node import RuntimeNode

from .messages import (
    CallbackType,
    InputMessage,
    SignalMessage,
    ActionMessage,
    DoraMessage,
)


class NodeExecutor:
    """ROS style node 'spinner' class.

    This class is responsible for handling the event loop and triggering callbacks.
    """

    input_id_type = Union[str, Iterable[str], Callable[["NodeExecutor"], Iterable[str]]]

    def __init__(self, node: RuntimeNode):
        """Initialize the NodeExecutor.

        Args:
            node: The RuntimeNode instance to execute.
        """
        self.node: RuntimeNode = node
        self._stopping: Event = Event()
        self._callback_list: List[Tuple[NodeExecutor.input_id_type, CallbackType]] = []
        self._callback_dict: Dict[str, CallbackType] = {}
        self.logger = logging.getLogger(f"{__name__}.{self.node.node_id}")
        self._runner: Union[asyncio.Task, None] = None
        self._shutdown_timeout = 5.0  # seconds
        self._pending_tasks: set[asyncio.Task] = set()

        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def register_callback(
        self,
        func: Optional[CallbackType] = None,
        *,
        input_ids: input_id_type,
    ) -> Union[CallbackType, Callable[[CallbackType], CallbackType]]:
        """Register a callback for an input id or ids.

        Args:
            func: The function to register.
            input_ids: The input id or ids to register the callback for.

        input_ids supports:
            - A single string ID
            - An iterable of string IDs (list/tuple/set)
            - A callable taking `self` and returning an iterable of IDs (resolved at instance init)
        """

        def decorator(func: CallbackType) -> CallbackType:
            self._callback_list.append((input_ids, func))
            return func

        if func is None:
            return decorator
        else:
            return decorator(func)

    def _resolve_callbacks(self) -> None:
        """Resolve and expand the input ids to the input id map."""
        callback_dict: Dict[str, CallbackType] = {}

        def assign_callback(input_id: str, callback: CallbackType) -> None:
            if input_id in callback_dict:
                self.logger.warning(
                    f"Overriding existing callback for input id {input_id}"
                )
            callback_dict[input_id] = callback

        for input_id, callback in self._callback_list:
            if isinstance(input_id, str):
                assign_callback(input_id, callback)
            elif isinstance(input_id, Iterable):
                for id in input_id:
                    assign_callback(id, callback)
            elif callable(input_id):
                input_ids = input_id(self)
                for id in input_ids:
                    assign_callback(id, callback)
            else:
                raise RuntimeError(f"Invalid input id type: {type(input_id)}")

        self._callback_dict = callback_dict

    async def _handle_action_callback(self, event: InputMessage) -> None:
        """Handle incoming action requests via the executor."""
        try:
            # Delegate to the node's action handler
            self.node._handle_action(event.raw_event)
        except Exception as e:
            self.logger.error(f"Error handling action request: {e}", exc_info=True)

    def _signal_handler(self, signum: int, frame) -> None:
        """Handle system signals for graceful shutdown."""
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown")
        self.stop()

    def start(self, method: Literal["async"] = "async") -> None:
        """
        Start the node executor.

        Args:
            method: The method to use to start the executor.

        method supports:
            - "async": Start the executor in an asyncio event loop.
        """
        match method:
            case "async":
                asyncio.run(self.spin())
            case _:
                raise ValueError(f"Invalid method: {method}")

    async def spin(self) -> None:
        """Main event loop with comprehensive error handling."""
        self._resolve_callbacks()
        self.logger.info("Starting node executor spin loop")

        try:
            async for event in self.node:
                if isinstance(event, SignalMessage) and event.signal == "STOP":
                    self.logger.info("Received STOP signal, shutting down executor")
                    self.stop()

                if self._stopping.is_set():
                    break

                try:
                    # NOTE: this is not a blocking call
                    task = asyncio.create_task(self._handle_message(event))
                    self._pending_tasks.add(task)
                    task.add_done_callback(self._pending_tasks.discard)
                except Exception as e:
                    self.logger.error(f"Error processing event: {e}", exc_info=True)
                    # Continue processing other events

                if len(self._pending_tasks) >= 100:
                    self.logger.warning(
                        f"Abnormal number of pending tasks: {len(self._pending_tasks)}"
                    )

        except Exception as e:
            self.logger.error(f"Fatal error in event loop: {e}", exc_info=True)
            raise
        finally:
            self.logger.info("Node executor spin loop ended")

    async def _handle_message(self, event: DoraMessage) -> None:
        """Handle a message from the node."""
        if isinstance(event, ActionMessage):
            await self.node.action_handler.handle_action(event)
        elif isinstance(event, InputMessage):
            if event.id == "stop":
                self.stop()
                return

            if event.id in self._callback_dict:
                callback = self._callback_dict[event.id]
                try:
                    if inspect.iscoroutinefunction(callback):
                        await callback(event)
                    else:
                        callback(event)
                except Exception as e:
                    callback_name = getattr(callback, "__name__", str(callback))
                    self.logger.error(
                        f"Callback {callback_name} failed for input {event.id}: {e}",
                        exc_info=True,
                    )
                    # Continue processing other events instead of crashing
            else:
                self.logger.warning(f"No callback registered for input {event.id}")

    def join(self) -> None:
        """Join the node executor.

        This method will block until the node executor is stopped.
        """
        if self._runner is not None:
            self._runner.join()

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the node executor with timeout handling.

        Args:
            timeout: Maximum time to wait for graceful shutdown. If None, uses default timeout.
        """
        timeout = timeout or self._shutdown_timeout
        self.logger.info("Stopping node executor")
        self._stopping.set()

        # wait for the runner to finish
        if self._runner is not None:
            if isinstance(self._runner, asyncio.Task):
                self.logger.info("Cancelling async task")
                self._runner.cancel()
            else:
                raise RuntimeError(f"Invalid runner type: {type(self._runner)}")

            self._runner = None
            self.logger.info("Node executor stopped")
