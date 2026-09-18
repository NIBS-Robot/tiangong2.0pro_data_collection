from dataclasses import dataclass
from typing import Callable, Awaitable, Optional

# Setting tailscale mtu to 1400 fixes the bytestream timeout problem
LIVEKIT_RPC_BYTE_LIMIT = 10 * 1024  # consider base64 size increase
DEFAULT_TIMEOUT_DURATION = 10000  # 10000ms (10s)


@dataclass
class ExtRpcInvocationData:
    """
    Data passed to method handler for incoming RPC invocations

    Attributes:
        request_id (str): The unique request ID
        caller_identity (str): The unique participant identity of the caller
        payload (bytes): The payload of the request
        timeout_ms (int): The maximum time the caller will wait for a response
    """

    request_id: str
    caller_identity: str
    payload: bytes
    timeout_ms: int


ExtRpcHandler = Callable[[ExtRpcInvocationData], Awaitable[Optional[bytes]]]


def large_payload(func):
    """
    Marks a function as handling large request or response payloads

    Note: This decorator enforces bytestream mode
    """
    func._expect_large_payload = True
    return func
