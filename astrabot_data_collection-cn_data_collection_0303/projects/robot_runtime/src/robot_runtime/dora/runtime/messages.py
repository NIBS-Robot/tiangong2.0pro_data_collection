"""
Message types, protocols, and type definitions for the Dora runtime system.
"""

from typing import Protocol, Union, Literal, Any, TypeVar
from pydantic import BaseModel, Field, SkipValidation, UUID4, ConfigDict
from robot_runtime.dora import DataType, BaseNode
from robot_runtime.dora.util import decode_data
import pyarrow as pa

NodeConfigType = TypeVar("NodeConfigType", bound=BaseNode)


# Action-related message types
class ActionMeta(BaseModel):
    """Metadata for action communication."""

    action_type: Literal["REQUEST", "RESPONSE"] = Field(
        description="The type of the action"
    )
    uuid: UUID4 = Field(description="The uuid of the request")
    caller_id: str = Field(description="The node id of the caller")
    method_name: str = Field(description="The method name of the request")
    receiver_id: str = Field(
        description="The node id of the receiver, discover based on method name if None",
        default="unknown",
    )
    payload_type: DataType = Field(description="The type of the payload")


class ActionRequest(ActionMeta):
    """Request message for action communication."""

    action_type: Literal["REQUEST"] = Field(
        description="The type of the action", default="REQUEST", init=False
    )


class ActionResponse(ActionMeta):
    """Response message for action communication."""

    action_type: Literal["RESPONSE"] = Field(
        description="The type of the action", default="RESPONSE", init=False
    )
    success: bool = Field(description="Whether the request succeeded")
    error: str = Field(
        description="The error message if the request failed", default=""
    )


# Type safety protocols for callbacks
class CallbackProtocol(Protocol):
    """Protocol for synchronous callback functions."""

    def __call__(self, event: "InputMessage") -> Any: ...


class AsyncCallbackProtocol(Protocol):
    """Protocol for asynchronous callback functions."""

    async def __call__(self, event: "InputMessage") -> Any: ...


class ActionProtocol(Protocol):
    """Protocol for action functions."""

    async def __call__(self, event: "ActionMessage") -> tuple[pa.Array, DataType]:
        """
        Return the payload and extra metadata for the action.

        Args:
            event: The action message

        Returns:
            tuple[pa.Array, dict]: The payload and extra metadata for the action
        """
        ...


CallbackType = Union[CallbackProtocol, AsyncCallbackProtocol]


class BaseDoraMessage(BaseModel):
    """Base class for all Dora messages."""

    type: Literal["INPUT", "SIGNAL", "ACTION"] = Field(
        description="The type of the message"
    )
    raw_event: dict = Field(description="The raw event from dora")


class InputMessage(BaseDoraMessage):
    """Message representing an input event from Dora."""

    type: Literal["INPUT"] = Field(default="INPUT", init=False)
    id: str = Field(description="The id of the input")
    prefix: str = Field(description="The prefix of the input", default="")
    graph_id: str = Field(description="The raw id of the input in the graph")
    meta: dict = Field(description="The meta of the input", default={})
    data_type: DataType = Field(description="The type of the data")
    _data: SkipValidation[Any]

    def model_post_init(self, __context):
        """Lazy evaluate the data."""
        self._processed_data: Any = None

    @property
    def data(self) -> Any:
        """Lazy evaluate the data."""
        if self._data is None:
            return None

        if self._processed_data is not None:
            return self._processed_data

        self._processed_data = decode_data(self._data, self.data_type)

        return self._processed_data


class SignalMessage(BaseDoraMessage):
    """Message representing a signal event from Dora."""

    type: Literal["SIGNAL"] = Field(default="SIGNAL", init=False)
    signal: str = Field(description="The signal name")


class ActionMessage(BaseDoraMessage):
    """Message representing an action event from Dora."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["ACTION"] = Field(default="ACTION", init=False)
    meta: ActionRequest | ActionResponse = Field(
        description="The action of the message"
    )
    payload: pa.Array = Field(description="The payload of the action")

    def decode_payload(self) -> Any:
        """Decode the payload of the action."""
        from robot_runtime.dora.util import decode_data

        return decode_data(self.payload, self.meta.payload_type)


DoraMessage = InputMessage | SignalMessage | ActionMessage
