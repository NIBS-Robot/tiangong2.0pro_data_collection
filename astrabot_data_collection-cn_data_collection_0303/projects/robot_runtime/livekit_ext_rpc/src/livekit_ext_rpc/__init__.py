"""Livekit Extended RPC"""

from importlib.metadata import version

__version__ = version("livekit-ext-rpc")

from .error import ExtRpcError
from .handler import ExtRpcInvocationData
from .handler import large_payload
from .core import ExtRpcService

__all__ = [
    "ExtRpcError",
    "ExtRpcInvocationData",
    "ExtRpcService",
    "large_payload",
]
