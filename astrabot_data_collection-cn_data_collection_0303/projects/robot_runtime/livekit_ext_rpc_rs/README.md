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
![Architecture Diagram](examples/img_req.png)

## Quick Start

### Basic Setup

```rust
use livekit::{
    Room,
    RoomOptions
};
use livekit_ext_rpc_rs::{
    ExtRpcService,
    ExtRpcInvocationData,
    error::{ExtRpcError, ErrorCode},
};

// Create room and RPC service
let token = create_token(&args.api_key, &args.api_secret, &args.room_name);
let (room, mut _rx) = Room::connect(&url, &token, RoomOptions::default()).await.unwrap();
let mut rpc_service = ExtRpcService::new();

// Setup RPC service with room
rpc_service.setup_room(room);

// Register RPC methods
fn handle_greet(data: ExtRpcInvocationData) -> Pin<Box<dyn Future<Output = Result<Option<Vec<u8>>, ExtRpcError>> + Send>> {
    Box::pin(async move {
        info!(
            "Received greeting from {}: {:?} request id {}, timeout {}",
            data.caller_identity, data.payload, data.request_id, data.timeout_ms
        );
        let greeting = format!("Hello, {}!", data.caller_identity).into_bytes();
        Ok(Some(greeting))
    })
}

rpc_service.register_method("greet".to_string(), handle_greet, false);

// (Optional) Publish your available methods so others can discover them
rpc_service.set_local_methods().await?;

// (Optional) Retrieve available methods from remote participants
let remote_methods = rpc_service.get_remote_methods()?;
info!("Methods available: {:?}", remote_methods);  // => {"alice": ["greet", ...]}
```

### Making RPC Calls

```rust
// Perform RPC call to another participant
match rpc_guard.perform_rpc("alice".to_string(), "greet".to_string(), b"initial".to_vec(), None).await {
    Ok(result) => info!(result),
    Err(e) => {
        error!("RPC Error {}: {}", e.code, e.message);
        if !e.data.is_none() {
            info!("Additional data: {}", e.data.unwrap());
        }
    }
}
```

### Large Payload Handling

```rust
rpc_service.register_method("process_file", handle_large_file, true)
```

## Core Concepts

### ExtRpcService

The main service struct that handles RPC functionality.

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

Custom error enum for RPC-related exceptions.

## API Reference

### ExtRpcService

#### setup_room
```rust
pub fn setup_room(&mut self, room: Room)
```
Setup room reference and event handlers. **Prefer to call before room connection.**

#### register_method
```rust
pub fn register_method(&mut self, method: String, handler: ExtRpcHandler)
```
Register an RPC method handler.

**Parameters:**
- `method`: Method name to register
- `handler`: Async function to handle the method

#### set_local_methods
```rust
pub async fn set_local_methods(&self) -> Result<(), ExtRpcError>
```
Update the available RPC method names for the local participant. **Must be called after room connection.**

#### get_remote_methods
```rust
pub fn get_remote_methods(&self) -> Result<DashMap<String, Vec<String>>, ExtRpcError>
```
Retrieve the available RPC method names for each remote participant. **Must be called after room connection.**

#### perform_rpc
```rust
pub async fn perform_rpc(
    &mut self,
    identity: String,
    method: String,
    payload: Vec<u8>,
    timeout_ms: Option<u32>
) -> Result<Vec<u8>, ExtRpcError>
```

Initiate an Extended RPC call to a remote participant.

**Parameters:**
- `identity`: The identity of the destination participant
- `method`: The method name to call
- `payload`: The request payload as bytes
- `timeout_ms`: Timeout for receiving a response (default: 10000ms)

**Returns:**
- `Result<Vec<u8>, ExtRpcError>`: The response payload or error

### ExtRpcError

Custom error enum for RPC errors.

#### Error Codes

| Code | Name | Description |
|------|------|-------------|
| 2000 | UnknownError | Unknown error occurred |
| 2001 | VersionNotSync | Package version not sync |
| 2002 | ReqIdNotMatch | RPC request ID not match |
| 2003 | ReqIdNotFound | RPC request ID not found |
| 2004 | MethodNotFound | Method not found at destination |
| 2005 | MethodException | Exception raised in method handler |
| 2006 | ResponseTimeout | RPC response timeout |
| 2007 | ResponseCanceled | RPC response canceled |
| 2008 | ByteDecodeError | Byte decode error |
| 2009 | ByteStreamError | Byte stream error |
| 2010 | SerializationError | Serialization error |
| 2011 | DeserializationError | Deserialization error |
| 2012 | ExecutionOrderError | Execution order error |

#### Methods

- `code()`: Get error code value
- `message()`: Get a readable error message
- `data()`: Get optional additional data associated with the error

### Handler Types

`ExtRpcHandler` is a type alias for async functions that handle RPC requests:

```rust
pub type ExtRpcHandler = Box<dyn Fn(ExtRpcInvocationData) -> Pin<Box<dyn Future<Output = Result<Option<Vec<u8>>, ExtRpcError>> + Send>> + Send + Sync>;
```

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
- **Bytestream Mode**: Used for payloads >10KB or when `expect_large_payload` is set to true

## Development

### Building from Source

1. Clone the repository
2. Install Rust toolchain: `rustup install stable`
3. Build the project: `cargo build --release`
4. Build examples: `cargo build --release --examples`

### Running Examples

```bash
# Run the alice_bob example
cargo run --example alice_bob -- --tasks large

# Run RPC server and client examples
cargo run --example rpc_server
cargo run --example rpc_client --tasks large
```

### Project Structure

```
livekit_ext_rpc_rs/
├── src/
│ ├── core.rs # Main RPC service implementation
│ ├── handler.rs # RPC handler utilities
│ ├── error.rs # Error handling
│ ├── utils.rs # Utility functions
│ ├── rpc_proto.rs # Generated protobuf bindings
│ └── lib.rs # Library entry point
├── examples/
│ ├── alice_bob.rs # Usage example
│ ├── rpc_server.rs # RPC server example
│ └── rpc_client.rs # RPC client example
├── proto/
│ └── livekit_ext_rpc.proto # Protocol buffer definitions
└── Cargo.toml # Rust package configuration
```


### Dependencies

- `livekit`: LiveKit Rust SDK
- `tokio`: Async runtime
- `prost`: Protocol Buffers support
- `serde`: Serialization support
- `dashmap`: Concurrent HashMap implementation
- `uuid`: UUID generation
- `log`: Logging framework

## Best Practices

1. **Always handle errors**: Use `Result<T, ExtRpcError>` return types and proper error handling
2. **Validate payloads**: Always validate payload data in handlers
3. **Set appropriate timeouts**: Consider data transfer latency when setting timeouts
4. **Clean up resources**: Properly disconnect rooms when done
5. **Use async/await**: Leverage Rust's async ecosystem for non-blocking operations

## Testing

Run the test suite:

```bash
# Run all tests
cargo test

# Run tests with output
cargo test -- --nocapture

# Run specific test
cargo test test_ext_rpc_service_new
```

## Troubleshooting

### Common Issues

1. **Method not found**: Ensure the method is registered on the target participant
2. **Timeout errors**: Increase timeout duration or optimize handler performance
3. **Connection issues**: Verify LiveKit server connectivity and room access
4. **Large payload failures**: Set `expect_large_payload: true` in handler info
5. **Binary data issues**: Ensure proper encoding/decoding of binary payloads
6. **Compilation errors**: Ensure you have the latest Rust toolchain and dependencies

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]
