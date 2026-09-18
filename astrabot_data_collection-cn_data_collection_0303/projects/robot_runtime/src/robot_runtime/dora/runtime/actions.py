"""
Action handling logic for the Dora runtime system.
"""

import asyncio
import logging
from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4
from pydantic import ValidationError
import pyarrow as pa

from .messages import ActionRequest, ActionResponse, ActionMessage, ActionProtocol
from robot_runtime.dora.util import encode_data
from robot_runtime.dora import DataType
import json

if TYPE_CHECKING:
    from robot_runtime.dora.runtime.node import RuntimeNode


class ActionHandler:
    """Handles all action request/response processing for RuntimeNode."""

    def __init__(self, node_id: str, dora_node: "RuntimeNode"):
        """
        Initialize the action handler.

        Args:
            node_id: The ID of this node
            dora_node: The underlying Dora node
            send_output_func: Function to send output messages
        """
        self.logger = logging.getLogger(f"action_handler.{node_id}")
        self.node_id = node_id
        self.dora_node: RuntimeNode = dora_node
        self.action_methods: dict[str, ActionProtocol] = {}
        self.action_request_promises: dict[UUID, asyncio.Future[ActionMessage]] = {}

    def register_action_method(self, method_name: str, func: ActionProtocol) -> None:
        """Register an action method."""
        if method_name in self.action_methods:
            raise RuntimeError(f"Action method {method_name} already exists")
        self.action_methods[method_name] = func
        setattr(func, "_dora_action_method_name", method_name)

    async def perform_action(
        self,
        method_name: str,
        payload: Any,
        payload_type: DataType = DataType.RAW,
        timeout: float = 1.0,
        receiver_id: str = "unknown",
    ) -> ActionMessage | None:
        """
        Perform an action request.

        Args:
            method_name: The name of the method to call.
            payload: The payload to send.
            payload_type: The type of the payload.
            timeout: The timeout of the request in seconds.
            receiver_id: The node id of the receiver, discover based on method name if None.

        Returns:
            The decoded payload and the action response.
        """
        request = ActionRequest(
            uuid=uuid4(),
            caller_id=self.node_id,
            method_name=method_name,
            receiver_id=receiver_id,
            payload_type=payload_type,
        )
        data = encode_data(payload, payload_type)

        self.dora_node.send_output(
            "_action_out",
            data,
            metadata=json.loads(request.model_dump_json()),
        )

        if request.uuid in self.action_request_promises:
            raise RuntimeError(f"Action request {request.uuid} already exists")

        self.action_request_promises[request.uuid] = (
            asyncio.get_event_loop().create_future()
        )

        try:
            response: ActionMessage = await asyncio.wait_for(
                self.action_request_promises[request.uuid],
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            self.logger.error(f"Action request {request.uuid} timed out")
            return None

        self.action_request_promises.pop(request.uuid)

        return response

    async def handle_action(self, event: ActionMessage) -> None:
        """Handle an action request/response."""
        if isinstance(event.meta, ActionRequest):
            await self.handle_action_request(event)
        elif isinstance(event.meta, ActionResponse):
            self.handle_action_response(event)
        else:
            raise RuntimeError(f"Unknown action type: {event.meta.action_type}")

    def handle_action_response(self, event: ActionMessage) -> None:
        """Handle an action response.

        Args:
            event: The event to handle.
        """
        response = event.meta
        if response.caller_id != self.node_id:
            return
        if response.uuid not in self.action_request_promises:
            raise RuntimeError(f"Pending action request {response.uuid} not found")
        self.action_request_promises[response.uuid].set_result(event)

    async def handle_action_request(self, event: ActionMessage) -> None:
        """Handle an action request by dispatching to registered action methods."""
        try:
            request_meta = event.meta
            method_name = request_meta.method_name

            if method_name not in self.action_methods:
                error_msg = f"Unknown action method: {method_name}"
                self.logger.error(error_msg)
                await self.send_action_response(request_meta, False, error_msg, None)
                return

            # Get the registered action method
            action_func: ActionProtocol = self.action_methods[method_name]

            try:
                # Execute the action method
                result: tuple[pa.Array, DataType] = await action_func(event)
                payload: pa.Array = result[0]
                payload_type: DataType = result[1]

            except Exception as e:
                error_msg = f"Action method {method_name} failed: {str(e)}"
                self.logger.error(error_msg, exc_info=True)
                await self.send_action_response(request_meta, False, error_msg, None)

            await self.send_action_response(
                request_meta=request_meta,
                success=True,
                error="",
                payload=payload,
                payload_type=payload_type,
            )

        except ValidationError as e:
            self.logger.error(f"Invalid action request metadata: {e}")
        except Exception as e:
            self.logger.error(f"Error handling action request: {e}", exc_info=True)

    async def send_action_response(
        self,
        request_meta: ActionRequest,
        success: bool,
        error: str,
        payload: pa.Array | None = None,
        payload_type: DataType | None = None,
    ) -> None:
        """Send an action response back to the caller."""
        payload: pa.Array = payload or pa.array([])
        payload_type: DataType = payload_type or DataType.RAW

        try:
            response_meta = ActionResponse(
                uuid=request_meta.uuid,
                caller_id=request_meta.caller_id,
                method_name=request_meta.method_name,
                receiver_id=self.node_id,
                payload_type=payload_type,
                success=success,
                error=error,
            )

            self.dora_node.send_output(
                "_action_out",
                payload,
                metadata=json.loads(response_meta.model_dump_json()),
            )

        except Exception as e:
            self.logger.error(f"Failed to send action response: {e}", exc_info=True)
