"""
Runtime submodule for Dora - contains all runtime-related functionality.
"""

# Core runtime components
from .node import RuntimeNode
from .executor import NodeExecutor

# Message types and protocols
from .messages import (
    BaseDoraMessage,
    InputMessage,
    SignalMessage,
    ActionMeta,
    ActionRequest,
    ActionResponse,
    CallbackType,
    CallbackProtocol,
    AsyncCallbackProtocol,
    NodeConfigType,
    ActionProtocol,
    ActionMessage,
)

# Action handling
from .actions import ActionHandler

__all__ = [
    # Core classes
    "RuntimeNode",
    "NodeExecutor",
    "ActionHandler",
    # Message types
    "BaseDoraMessage",
    "InputMessage",
    "SignalMessage",
    "ActionMeta",
    "ActionRequest",
    "ActionResponse",
    # Type protocols
    "CallbackType",
    "CallbackProtocol",
    "AsyncCallbackProtocol",
    "NodeConfigType",
    "ActionProtocol",
    "ActionMessage",
]
