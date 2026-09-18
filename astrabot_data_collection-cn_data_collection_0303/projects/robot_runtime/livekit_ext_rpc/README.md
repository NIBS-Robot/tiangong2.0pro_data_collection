# LiveKit Extended RPC

A Python library that extends LiveKit's Remote Procedure Call (RPC) capabilities with support for larger payloads, binary data, dynamic mode switching, and enhanced error handling.

## Features

- **Dynamic Transport Switching**: Automatically switches between RPC and bytestream modes
- **Large Payload Support**: Handle binary data and large files via bytestream mode
- **Standard RPC Mode**: Efficient communication for small payloads using built-in RPC
- **Error Handling**: Comprehensive error management with custom error types
- **Async/Await Support**: Full asynchronous operation support
- **Protocol Buffers**: Type-safe communication using protobuf definitions
- **Handshake Protocol**: Reliable connection establishment with version negotiation
- **Method Discovery**: Publish and retrieve available RPC methods via participant attributes

## Workflow
![Architecture Diagram](src/livekit_ext_rpc/examples/img_req.png)

## Quick Start

### Basic Setup

```python
import asyncio
from livekit import rtc
from livekit_ext_rpc import ExtRpcService, ExtRpcInvocationData, ExtRpcError

# Create room and RPC service
room = rtc.Room()
rpc_service = ExtRpcService()

# Setup RPC service with room
rpc_service.setup_room(room)

# Register RPC methods
async def handle_greet(data: ExtRpcInvocationData):
    return b"Hello, " + data.caller_identity.encode()

rpc_service.register_method("greet", handle_greet)

# Connect to LiveKit room
await room.connect(url, token)

# (Optional) Publish your available methods so others can discover them
await rpc_service.set_local_methods()

# (Optional) Retrieve available methods from remote participants
print(rpc_service.get_remote_methods())  # => {"alice": ["greet", ...]}
```

### Making RPC Calls

```python
# Perform RPC call to another participant
try:
    result = await rpc_service.perform_rpc(
        identity="alice",
        method="greet",
        payload=b"Hello there!"
    )
    print(result)  # b"Hello, bob"
except ExtRpcError as e:
    print(f"RPC Error {e.code}: {e.message}")
    if e.data:
        print(f"Additional data: {e.data}")
```

### Large Payload Handling

```python
from livekit_ext_rpc import large_payload

@large_payload
async def handle_large_file(data):
    # This method will always use bytestream mode
    # Handle large binary request or response
    return b"File processed successfully"

rpc_service.register_method("process_file", handle_large_file)
```

## Core Concepts

### ExtRpcService

The main service class that handles RPC functionality.

- `setup_room(room)`: Setup room reference and event handlers
- `register_method(method, handler)`: Register an RPC method handler
- `set_local_methods()`: Advertise local method names via participant attributes
- `get_remote_methods()`: Retrieve available method names for each remote participant
- `perform_rpc(identity, method, payload, timeout_ms)`: Initiate an RPC call

### ExtRpcInvocationData

Data structure passed to method handlers containing:

- `request_id`: Unique request identifier
- `caller_identity`: Identity of the calling participant
- `payload`: Request payload as bytes
- `timeout_ms`: Timeout duration in milliseconds

### ExtRpcError

Custom error class for RPC-related exceptions.


## API Reference

### ExtRpcService

#### setup_room
```python
def setup_room(self, room: rtc.Room)
```
Setup room reference and event handlers. **Prefer to call before room connection.**

#### register_method
```python
def register_method(self, method: str, handler: ExtRpcHandler)
```
Register an RPC method handler.

**Parameters:**
- `method`: Method name to register
- `handler`: Async function to handle the method

#### set_local_methods
```python
async def set_local_methods(self) -> None
```
Update the available RPC method names for the local participant. **Must be called after room connection.**

#### get_remote_methods
```python
def get_remote_methods(self) -> dict[str, list[str]]
```
Retrieve the available RPC method names for each remote participant. **Must be called after room connection.**

#### perform_rpc
```python
async def perform_rpc(
    self,
    *,
    identity: str,
    method: str,
    payload: bytes,
    timeout_ms: Optional[int] = None
) -> bytes
```

Initiate an Extended RPC call to a remote participant.

**Parameters:**
- `identity`: The identity of the destination participant
- `method`: The method name to call
- `payload`: The request payload as bytes
- `timeout_ms`: Timeout for receiving a response (default: 10000ms)

**Returns:**
- `bytes`: The response payload

**Raises:**
- `ExtRpcError`: Error code and message

### ExtRpcError

Custom exception class for RPC errors.

#### Error Codes

| Code | Name | Description |
|------|------|-------------|
| 2000 | UNKNOWN_ERROR | Unknown error occurred |
| 2001 | VERSION_NOT_SYNC | Package version not sync |
| 2002 | REQ_ID_NOT_MATCH | RPC request ID not match |
| 2003 | REQ_ID_NOT_FOUND | RPC request ID not found |
| 2004 | METHOD_NOT_FOUND | Method not found at destination |
| 2005 | METHOD_EXCEPTION | Exception raised in method handler |
| 2006 | RESPONSE_TIMEOUT | RPC response timeout |
| 2007 | RESPONSE_CANCELED | RPC response canceled |
| 2008 | BYTE_DECODE_ERROR | Byte decode error |
| 2009 | BYTE_STREAM_ERROR | Byte stream error |
| 2010 | SERIALIZATION_ERROR | Serialization error |
| 2011 | DESERIALIZATION_ERROR | Deserialization error |
| 2012 | EXECUTION_ORDER_ERROR | Execution order error |

#### Properties

- `code`: Error code value
- `message`: A readable error message
- `data`: Optional additional data associated with the error

### Decorator

`@large_payload`

Enforces a method to use bytestream mode regardless of payload size. This ensures consistent streaming behavior for methods that are designed to handle large data.

## Protocol

The library uses a custom protocol built on top of LiveKit's RPC and bytestream capabilities.

### Message Types

#### RpcHandshakeRequest
- `id`: Unique request ID
- `method`: Method to invoke
- `version`: Package version

#### RpcHandshakeResponse
- `id`: Echo request ID
- `error`: Optional handshake error
- `use_stream`: Stream flag

#### RpcProcessRequest
- `id`: Same request ID
- `payload`: Request payload as bytes
- `timeout_ms`: Timeout in milliseconds

#### RpcProcessResponse
- `id`: Same request ID
- `payload`: Response payload as bytes (oneof)
- `error`: Process error (oneof)

### Communication Flow

1. **Handshake**: Client sends handshake request to verify method availability and sync version
2. **Request**: Client sends actual request payload via RPC or bytestream and creates a future
3. **Response**: Server processes request and returns response to resolve future

### Transport Mode Selection
- **RPC Mode**: Used for payloads ≤10KB (consider size increase by 33% after base64 encode)
- **Bytestream Mode**: Used for payloads >10KB or when `@large_payload` decorator is applied

## Development

### Building from Source

1. Clone the repository
2. Install dependencies: `pip install -e .`
3. Compile protobuf files: `./scripts/compile_proto.sh`

This generates the necessary Python files from the protobuf definitions.

### Project Structure

```
livekit_ext_rpc/
├── src/livekit_ext_rpc/
│   ├── core.py                  # Main RPC service implementation
│   ├── handler.py               # RPC handler utilities
│   ├── error.py                 # Error handling
│   ├── utils.py                 # Utility functions
│   ├── livekit_ext_rpc_pb2.py   # Generated protobuf bindings
│   └── examples/
│       └── alice_bob.py         # Usage example
├── proto/
│   └── livekit_ext_rpc.proto    # Protocol buffer definitions
└── scripts/
    └── compile_proto.sh         # Protobuf compilation script
```

### Dependencies

- `livekit>=1.0.12`: LiveKit Python SDK
- `livekit-api>=1.0.5`: LiveKit API client
- `protobuf>=6.31.1`: Protocol Buffers support

## Best Practices

1. **Always handle errors**: Wrap RPC calls in try-catch blocks
2. **Validate payloads**: Always validate payload data in handlers
3. **Set appropriate timeouts**: Consider data transfer latency when setting timeouts
4. **Clean up resources**: Properly disconnect rooms when done

## Troubleshooting

### Common Issues

1. **Method not found**: Ensure the method is registered on the target participant
2. **Timeout errors**: Increase timeout duration or optimize handler performance
3. **Connection issues**: Verify LiveKit server connectivity and room access
4. **Large payload failures**: Apply `@large_payload` decorator and try again
5. **Binary data issues**: Ensure proper encoding/decoding of binary payloads

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]
