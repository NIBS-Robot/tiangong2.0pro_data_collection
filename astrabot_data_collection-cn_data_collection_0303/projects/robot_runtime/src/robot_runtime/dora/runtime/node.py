"""
Core RuntimeNode implementation for the Dora runtime system.
"""

import dora
import time
from robot_runtime.dora import DoraGraph, DataType
from robot_common.utils.utils_fn import force_getenv
from pathlib import Path
from typing import Type, Callable, Optional, AsyncIterator, Any, overload, Awaitable
import asyncio
from robot_runtime.dora.io import Output
from robot_runtime.dora.util import encode_data
import pyarrow as pa
from pydantic import ValidationError
import logging

from .messages import (
    NodeConfigType,
    DoraMessage,
    InputMessage,
    SignalMessage,
    ActionMessage,
    ActionRequest,
    ActionResponse,
)
from .actions import ActionHandler


class RuntimeNode:
    """Wrapper around the dora node to add runtime functionality."""

    def __init__(self, node_config_type: Type[NodeConfigType]):
        """Initialize the runtime node."""
        self.dora_node: dora.Node = dora.Node()
        self._node_config_type = node_config_type
        try:
            self._config_path: Path = Path(force_getenv("DORA_GRAPH_CONFIG_PATH"))
            self._node_id: str = force_getenv("DORA_NODE_ID")
        except ValueError as e:
            self.logger.warning(
                f"Environment variables not set: {e}. Extra interfaces will not be available."
            )
            self._config_path = Path(".")
            self._node_id = "unknown"
        self._graph_config: Optional[DoraGraph] = None
        self._config: Optional[NodeConfigType] = None

        # Initialize logger after _node_id is set
        self.logger = logging.getLogger(f"{__name__}.{self.node_id}")

        # Initialize action handler
        self.action_handler = ActionHandler(self.node_id, self)

    def __getattr__(self, name):
        """Forward unknown attributes to the dora node."""
        return getattr(self.dora_node, name)

    @property
    def node_id(self) -> str:
        """Get the node id."""
        return self._node_id

    @property
    def graph_config(self) -> DoraGraph:
        """Get the graph config, note that it may be large"""
        if self._graph_config is None:
            self._read_graph_config()
        return self._graph_config

    @property
    def config(self) -> NodeConfigType:
        """Get the node config."""
        if self._config is None:
            self._read_node_config()
        return self._config

    @property
    def outputs(self) -> dict[str, Output]:
        """Get the outputs of the node."""
        return self.config.outputs

    @overload
    def send(self, name: str, data: Any, metadata: dict | None = None) -> None: ...

    @overload
    def send(self, port: Output, data: Any, metadata: dict | None = None) -> None: ...

    def send(self, port: Output | str, data: Any, metadata: dict | None = None) -> None:
        """Output data to the node.

        Args:
            port: The port to output to. Can be a string (name of the output) or a Output instance.
            data: The data to output.
            metadata: The metadata to output.
        """
        if isinstance(port, str):
            port = self.config.outputs[port]

        data: pa.Array = encode_data(data, port.data_type)

        self.dora_node.send_output(port.name, data, metadata=metadata)

    def action_method(
        self, func: Callable[..., Awaitable[Any]] | None = None, *, method_name: str
    ) -> Callable:
        """Decorator to register a method as an action method.

        Args:
            func: The function to register.
            method_name: The name of the method to register, must be asynchronous.

        Usage:
            .. code-block:: python

                runtime_node = RuntimeNode(MyNodeConfig)
                @runtime_node.action_method(method_name="add")
                async def add(a: int, b: int) -> int:
                    return a + b

            or call directly:

            .. code-block:: python

                async def add(a: int, b: int) -> int:
                    return a + b

                runtime_node = RuntimeNode(MyNodeConfig)
                runtime_node.action_method(add, method_name="add")
        """

        def decorator(func: Callable) -> Callable:
            import inspect

            if not inspect.iscoroutinefunction(func):
                raise ValueError(f"Action method {method_name} must be asynchronous")

            self.action_handler.register_action_method(method_name, func)
            return func

        if func is None:
            return decorator
        else:
            return decorator(func)

    async def perform_action(
        self,
        method_name: str,
        payload: Any,
        payload_type: DataType = DataType.RAW,
        timeout: float = 10.0,
        receiver_id: str = "unknown",
    ) -> ActionMessage | None:
        """Perform an action request.

        Args:
            method_name: The name of the method to call.
            payload: The payload to send.
            payload_type: The type of the payload.
            timeout: The timeout of the request in seconds.
            receiver_id: The node id of the receiver, discover based on method name if None.

        Returns:
            The decoded payload and the action response.
        """
        return await self.action_handler.perform_action(
            method_name, payload, payload_type, timeout, receiver_id
        )

    def _read_graph_config(self):
        """Read the graph configuration from disk."""
        graph_config_path = self._config_path / "graph.json"
        if not graph_config_path.exists():
            raise FileNotFoundError(f"Graph config file {graph_config_path} not found")
        self._graph_config = DoraGraph.model_validate_json(
            graph_config_path.read_text()
        )

    def _read_node_config(self):
        """Read the node configuration from disk."""
        node_config_path = self._config_path / f"{self.node_id}.json"
        if not node_config_path.exists():
            raise FileNotFoundError(f"Node config file {node_config_path} not found")
        self._config = self._node_config_type.model_validate_json(
            node_config_path.read_text()
        )

    def _parse_dora_event(self, event: dict) -> DoraMessage | None:
        """
        Parse a raw dora event dict into a typed DoraMessage.

        Args:
            event: Raw event dictionary from dora.Node.next()

        Returns:
            DoraMessage: Typed message (InputMessage or SignalMessage)
        """
        if event.get("type") == "INPUT":
            if event.get("id") is not None and event["id"].startswith("_action_"):
                return self._parse_action_message(event)
            else:
                return self._parse_input_message(event)
        else:
            return SignalMessage(
                signal=event["type"],
                raw_event=event,
            )

    def _parse_action_message(self, event: dict) -> ActionMessage | None:
        """Parse an action message from a raw dora event dict."""

        if event.get("metadata") is None:
            self.logger.warning(f"Action message has no metadata: {event}")
            return None

        meta = event["metadata"]
        if meta.get("action_type") is None:
            self.logger.warning(f"Action message has no action_type: {meta}")
            return None

        action_type = meta["action_type"]
        MetaType: type[ActionRequest | ActionResponse]
        if action_type == "REQUEST":
            MetaType = ActionRequest
        elif action_type == "RESPONSE":
            MetaType = ActionResponse
        else:
            self.logger.warning(
                f"Action message {event} has invalid action_type: {action_type}"
            )
            return None

        try:
            meta = MetaType.model_validate(meta)
        except ValidationError as e:
            self.logger.warning(f"Action message has invalid metadata: {e}")
            return None

        return ActionMessage(
            raw_event=event,
            meta=meta,
            payload=event["value"],
        )

    def _parse_input_message(self, event: dict) -> InputMessage:
        """Parse an input message from a raw dora event dict."""
        graph_id: str = event["id"]
        prefix: str = ""
        id: str
        if graph_id.count(".") > 1:
            prefix = ".".join(graph_id.split(".")[:-1])
            id = graph_id.split(".")[-1]
        else:
            id = graph_id

        data_type: DataType = self.config.inputs[id].data_type
        return InputMessage(
            raw_event=event,
            meta=event.get("metadata", {}),
            id=id,
            prefix=prefix,
            graph_id=graph_id,
            data_type=data_type,
            _data=event.get("value"),
        )

    async def __aiter__(self) -> AsyncIterator[DoraMessage]:
        """Async iterator for dora events.

        Yields:
            DoraMessage: Typed dora message (InputMessage or SignalMessage)

        Example:
            .. code-block:: python

                async for event in runtime_node:
                    if isinstance(event, InputMessage):
                        print(f"Received input: {event.id}")
                    elif isinstance(event, SignalMessage):
                        break
        """
        while True:
            event = await self.anext(timeout=0.0001)
            if event is not None:
                yield event

    async def anext(self, timeout: float = 0.0001) -> DoraMessage | None:
        """
        Async version of next() method.

        Args:
            timeout: Maximum time to wait for an event in seconds

        Returns:
            Optional[DoraMessage]: Typed dora message or None if timeout

        Example:
            .. code-block:: python

                event = await runtime_node.anext(timeout=0.1)
                if event:
                    if isinstance(event, InputMessage):
                        print(f"Got input: {event.id}")
                    elif isinstance(event, SignalMessage):
                        print(f"Got signal: {event.signal}")
        """
        start = time.time()
        while time.time() - start < timeout:
            event = self.dora_node.next(timeout=0.0001)

            # drop connection on None
            if event is None:
                self.logger.warning("Connection dropped.")
                continue

            # ignore timeout error manually
            if event.get("type") == "ERROR" and event.get("error").startswith(
                "Timeout"
            ):
                # No event available, yield control to allow other async tasks
                await asyncio.sleep(0.001)
                continue

            if event := self._parse_dora_event(event):
                return event

        return None
