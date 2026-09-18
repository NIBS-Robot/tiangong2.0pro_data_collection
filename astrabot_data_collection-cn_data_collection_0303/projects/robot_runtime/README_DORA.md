# Robot Runtime - Dora Integration

This document provides a comprehensive guide to the `robot_runtime.dora` module, which provides a high-level Python API for building and running distributed robotics applications using the [Dora](https://github.com/dora-rs/dora) dataflow framework.

## Table of Contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
- [Public API Reference](#public-api-reference)
- [Graph Construction](#graph-construction)
- [Runtime System](#runtime-system)
- [Action System](#action-system)
- [Examples](#examples)
- [Best Practices](#best-practices)

## Overview

The `robot_runtime.dora` module provides:

- **Declarative Graph Construction**: Define dataflow graphs using Python classes
- **Runtime Wrapper**: High-level API for executing nodes with async support
- **Action System**: RPC-like communication between nodes
- **Type Safety**: Full typing support with Pydantic models
- **Integration**: Seamless integration with existing Python robotics libraries

## Core Concepts

### Nodes
Nodes are the fundamental units of computation in a Dora graph. Each node processes input data and produces output data.

### Dataflow
Data flows between nodes through typed connections, enabling real-time distributed processing.

### Actions
Actions provide RPC-like communication for request-response patterns between nodes.

### Runtime
The runtime system handles node execution, message routing, and lifecycle management.

## Public API Reference

### Core Classes

```python
from robot_runtime.dora import (
    # Graph construction
    DoraGraph,
    BaseNode,
    DoraNodeChild,

    # I/O types
    DataType,
    NodeInput,
    NodeOutput,
    TimerOutput,

    # Sources
    PythonSource,
    RustSource,
)

from robot_runtime.dora.runtime import (
    # Runtime components
    RuntimeNode,
    NodeExecutor,

    # Message types
    InputMessage,
    SignalMessage,
    ActionMessage,
)
```

### Data Types

```python
class DataType(Enum):
    """Supported data types for node I/O."""
    RAW = "raw"
    DICT = "dict"
    SCALAR = "scalar"
    IMAGE = "image"
```

## Graph Construction

### Creating Nodes

```python
from robot_runtime.dora import DoraNodeChild, NodeInput, NodeOutput, PythonSource, DataType

class SensorNode(DoraNodeChild):
    """A sensor node that publishes data."""

    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [
            NodeInput(name="trigger", data_type=DataType.SCALAR)
        ]

    def _outputs(self):
        return [
            NodeOutput(name="sensor_data", data_type=DataType.DICT)
        ]

class ProcessorNode(DoraNodeChild):
    """A processing node that transforms data."""

    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [
            NodeInput(name="raw_data", data_type=DataType.DICT)
        ]

    def _outputs(self):
        return [
            NodeOutput(name="processed_data", data_type=DataType.DICT)
        ]
```

### Building Graphs

```python
from robot_runtime.dora import DoraGraph, TimerOutput

# Create nodes
sensor = SensorNode(id="sensor")
processor = ProcessorNode(id="processor")

# Connect sensor trigger to a timer
sensor.inputs["trigger"].with_source(
    TimerOutput(interval="millis/100")  # 10 Hz
)

# Connect processor input to sensor output
processor.inputs["raw_data"].with_source(
    sensor.outputs["sensor_data"]
)

# Create and build graph
graph = DoraGraph(
    name="sensor_processing_pipeline",
    nodes=[sensor, processor]
)

# Build the graph (generates Dora YAML config)
graph.build()

# Run the graph
graph.run()
```

### Advanced Graph Features

```python
# Environment variables
graph = DoraGraph(
    name="advanced_graph",
    nodes=[sensor, processor],
    global_envs={
        "LOG_LEVEL": "DEBUG",
        "DATA_PATH": "/tmp/robot_data"
    },
    enable_action=True  # Enable action system
)

# Node groups for organization
from robot_runtime.dora import NodeGroupChild

class SensorGroup(NodeGroupChild):
    def _nodes(self):
        return [
            SensorNode(id="camera"),
            SensorNode(id="lidar"),
        ]

# Add group to graph
sensor_group = SensorGroup(id="sensors")
graph.add(sensor_group)
```

## Runtime System

### Basic Runtime Usage

```python
from robot_runtime.dora.runtime import RuntimeNode, NodeExecutor

class MyNodeConfig(BaseNode):
    """Configuration for runtime node."""

    inputs: dict[str, NodeInput] = {
        "sensor_data": NodeInput(name="sensor_data", data_type=DataType.DICT)
    }
    outputs: dict[str, NodeOutput] = {
        "result": NodeOutput(name="result", data_type=DataType.DICT)
    }

def main():
    # Create runtime node
    node = RuntimeNode(MyNodeConfig)
    executor = NodeExecutor(node)

    # Register callback for input handling
    @executor.register_callback(input_ids="sensor_data")
    async def handle_sensor_data(event: InputMessage) -> None:
        # Decode the input data
        data = event.data
        print(f"Received sensor data: {data}")

        # Process the data
        result = {"processed": data, "timestamp": time.time()}

        # Send output
        node.send("result", result)

    # Start the executor
    executor.start()

if __name__ == "__main__":
    main()
```

### Advanced Callback Registration

```python
# Multiple input IDs
@executor.register_callback(input_ids=["camera", "lidar"])
async def handle_sensors(event: InputMessage) -> None:
    if event.id == "camera":
        handle_camera_data(event.data)
    elif event.id == "lidar":
        handle_lidar_data(event.data)

# Dynamic input IDs
def get_sensor_inputs(executor):
    return [f"sensor_{i}" for i in range(4)]

@executor.register_callback(input_ids=get_sensor_inputs)
async def handle_all_sensors(event: InputMessage) -> None:
    sensor_id = event.id.split("_")[1]
    process_sensor_data(sensor_id, event.data)

# Using decorators
executor = NodeExecutor(node)

@executor.register_callback(input_ids="timer")
async def periodic_task(event: InputMessage) -> None:
    await perform_periodic_processing()
```

### Message Handling

```python
async def message_handler(event: InputMessage) -> None:
    # Access message properties
    print(f"Message ID: {event.id}")
    print(f"Graph ID: {event.graph_id}")
    print(f"Prefix: {event.prefix}")
    print(f"Data type: {event.data_type}")

    # Decode data (lazy loading)
    data = event.data

    # Access raw event if needed
    raw = event.raw_event
```

## Action System

### Defining Action Methods

```python
import pyarrow as pa
from robot_runtime.dora.runtime import ActionMessage

# Register action method
@node.action_method(method_name="process_data")
async def process_data(event: ActionMessage) -> tuple[pa.Array, DataType]:
    """Process data and return result."""

    # Decode the payload
    payload = event.decode_payload()

    # Process the data
    result = {
        "input": payload,
        "processed": payload["value"] * 2,
        "status": "success"
    }

    # Encode and return result
    from robot_runtime.dora.util import encode_data
    encoded_result = encode_data(result, DataType.DICT)
    return encoded_result, DataType.DICT
```

### Calling Actions

```python
# Perform action call
response = await node.perform_action(
    method_name="process_data",
    payload={"value": 42, "operation": "multiply"},
    payload_type=DataType.DICT,
    timeout=5.0,
    receiver_id="processor_node"
)

if response is not None:
    # Decode response
    result = response.decode_payload()
    print(f"Action result: {result}")
else:
    print("Action timed out or failed")
```

### Action Error Handling

```python
@node.action_method(method_name="safe_operation")
async def safe_operation(event: ActionMessage) -> tuple[pa.Array, DataType]:
    try:
        payload = event.decode_payload()

        # Validate input
        if "value" not in payload:
            raise ValueError("Missing required field 'value'")

        # Process
        result = {"result": payload["value"] ** 2}

        # Return success
        encoded = encode_data(result, DataType.DICT)
        return encoded, DataType.DICT

    except Exception as e:
        # Error handling is automatic - exception will be caught
        # and error response sent to caller
        raise e
```

## Examples

### Complete Sensor Processing Pipeline

```python
from robot_runtime.dora import (
    DoraGraph, DoraNodeChild, NodeInput, NodeOutput,
    PythonSource, TimerOutput, DataType
)
from robot_runtime.dora.runtime import RuntimeNode, NodeExecutor, InputMessage
import asyncio

# Define sensor node
class CameraSensorNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [NodeInput(name="tick", data_type=DataType.SCALAR)]

    def _outputs(self):
        return [NodeOutput(name="image", data_type=DataType.IMAGE)]

# Define processor node
class ImageProcessorNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [NodeInput(name="image", data_type=DataType.IMAGE)]

    def _outputs(self):
        return [NodeOutput(name="features", data_type=DataType.DICT)]

# Graph construction
def create_graph():
    camera = CameraSensorNode(id="camera")
    processor = ImageProcessorNode(id="processor")

    # Connect timer to camera
    camera.inputs["tick"].with_source(
        TimerOutput(interval="millis/100")  # 10 FPS
    )

    # Connect camera to processor
    processor.inputs["image"].with_source(
        camera.outputs["image"]
    )

    return DoraGraph(
        name="camera_pipeline",
        nodes=[camera, processor]
    )

# Camera node runtime
def camera_main():
    from camera_driver import CameraDriver

    node = RuntimeNode(CameraSensorNode)
    executor = NodeExecutor(node)
    camera = CameraDriver()

    @executor.register_callback(input_ids="tick")
    async def capture_frame(event: InputMessage) -> None:
        frame = await camera.capture()
        node.send("image", frame)

    executor.start()

# Processor node runtime
def processor_main():
    from image_processing import extract_features

    node = RuntimeNode(ImageProcessorNode)
    executor = NodeExecutor(node)

    @executor.register_callback(input_ids="image")
    async def process_image(event: InputMessage) -> None:
        image = event.data
        features = await extract_features(image)
        node.send("features", features)

    executor.start()

# Main execution
if __name__ == "__main__":
    graph = create_graph()
    graph.build()
    graph.run()
```

### Service Node with Actions

```python
from robot_runtime.dora.runtime import ActionMessage
import pyarrow as pa

class DatabaseServiceNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [NodeInput(name="heartbeat", data_type=DataType.SCALAR)]

    def _outputs(self):
        return []  # Service node, no regular outputs

def database_service_main():
    node = RuntimeNode(DatabaseServiceNode)
    executor = NodeExecutor(node)

    # Mock database
    database = {}

    @node.action_method(method_name="store_data")
    async def store_data(event: ActionMessage) -> tuple[pa.Array, DataType]:
        payload = event.decode_payload()
        key = payload["key"]
        value = payload["value"]

        database[key] = value

        result = {"success": True, "key": key}
        from robot_runtime.dora.util import encode_data
        return encode_data(result, DataType.DICT), DataType.DICT

    @node.action_method(method_name="retrieve_data")
    async def retrieve_data(event: ActionMessage) -> tuple[pa.Array, DataType]:
        payload = event.decode_payload()
        key = payload["key"]

        if key in database:
            result = {"success": True, "value": database[key]}
        else:
            result = {"success": False, "error": "Key not found"}

        from robot_runtime.dora.util import encode_data
        return encode_data(result, DataType.DICT), DataType.DICT

    @executor.register_callback(input_ids="heartbeat")
    async def heartbeat_handler(event: InputMessage) -> None:
        print(f"Database service alive: {len(database)} entries")

    executor.start()

# Client usage - CRITICAL: Executor must be spinning for actions to work!
def client_main():
    node = RuntimeNode(SomeClientNode)
    executor = NodeExecutor(node)

    # Register a callback that will make action calls
    @executor.register_callback(input_ids="trigger")
    async def handle_trigger(event: InputMessage) -> None:
        # Store data - this works because executor is spinning
        store_response = await node.perform_action(
            method_name="store_data",
            payload={"key": "user_123", "value": {"name": "Alice", "age": 30}},
            payload_type=DataType.DICT,
            receiver_id="database_service"
        )

        if store_response and store_response.meta.success:
            print("Data stored successfully")

        # Retrieve data
        retrieve_response = await node.perform_action(
            method_name="retrieve_data",
            payload={"key": "user_123"},
            payload_type=DataType.DICT,
            receiver_id="database_service"
        )

        if retrieve_response and retrieve_response.meta.success:
            data = retrieve_response.decode_payload()
            print(f"Retrieved: {data}")

    # Start executor - REQUIRED for action handling!
    executor.start()
```

## Best Practices

### Node Design

1. **Single Responsibility**: Each node should have a clear, single purpose
2. **Stateless Processing**: Prefer stateless nodes when possible for better reliability
3. **Error Handling**: Always handle exceptions gracefully in callbacks and actions
4. **Resource Management**: Clean up resources properly in node shutdown

```python
class WellDesignedNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        # Clear, descriptive input names
        return [
            NodeInput(name="sensor_reading", data_type=DataType.DICT),
            NodeInput(name="control_signal", data_type=DataType.SCALAR)
        ]

    def _outputs(self):
        # Clear output specification
        return [
            NodeOutput(name="processed_result", data_type=DataType.DICT)
        ]

def main():
    node = RuntimeNode(WellDesignedNode)
    executor = NodeExecutor(node)

    # Initialize resources
    processor = DataProcessor()

    @executor.register_callback(input_ids="sensor_reading")
    async def handle_sensor_reading(event: InputMessage) -> None:
        try:
            data = event.data

            # Validate input
            if not isinstance(data, dict) or "value" not in data:
                print(f"Invalid sensor data: {data}")
                return

            # Process
            result = await processor.process(data)

            # Send result
            node.send("processed_result", result)

        except Exception as e:
            print(f"Error processing sensor reading: {e}")
            # Don't re-raise - let other messages continue

    try:
        executor.start()
    finally:
        # Clean up resources
        processor.cleanup()
```

### Critical Architecture Requirements

1. **Executor Must Spin**: For action request-response to work, the NodeExecutor MUST be actively spinning via `executor.start()` or `executor.spin()`. Action calls (`perform_action`) will timeout without a spinning executor.

2. **Action Flow**:
   - Action calls (`perform_action`) send requests through the Dora network
   - The target node's executor must be spinning to receive these requests
   - The executor routes requests to registered action methods
   - Responses are sent back through the network

```python
# ❌ WRONG: This will timeout - no executor spinning
def broken_example():
    node = RuntimeNode(MyNodeConfig)
    # This will timeout because no executor is running to handle responses
    response = await node.perform_action("some_method", {})

# ✅ CORRECT: Executor spinning enables action handling
def working_example():
    node = RuntimeNode(MyNodeConfig)
    executor = NodeExecutor(node)

    @executor.register_callback(input_ids="timer")
    async def handle_timer(event):
        # This works because executor is spinning
        response = await node.perform_action("some_method", {})

    executor.start()  # REQUIRED!
```

### Performance Considerations

1. **Async/Await**: Use async/await for I/O bound operations
2. **Batching**: Batch operations when possible to reduce overhead
3. **Memory Management**: Be mindful of memory usage in long-running nodes
4. **Error Recovery**: Implement proper error recovery mechanisms

### Testing

```python
import pytest
from unittest.mock import Mock, patch

@pytest.mark.asyncio
async def test_node_callback():
    """Test node callback functionality."""

    # Setup
    mock_config = Mock()
    mock_config.inputs = {"test_input": Mock(data_type=DataType.DICT)}

    with patch('robot_runtime.dora.runtime.node.RuntimeNode') as mock_runtime:
        node = RuntimeNode(mock_config)
        executor = NodeExecutor(node)

        # Test callback registration
        callback_called = False

        @executor.register_callback(input_ids="test_input")
        async def test_callback(event: InputMessage):
            nonlocal callback_called
            callback_called = True

        # Resolve callbacks
        executor._resolve_callbacks()

        # Test message handling
        test_event = InputMessage(
            id="test_input",
            prefix="",
            graph_id="test_input",
            data_type=DataType.DICT,
            _data={"test": "data"},
            raw_event={}
        )

        await executor._handle_message(test_event)
        await asyncio.sleep(0.01)  # Wait for async task

        assert callback_called
```

### Configuration Management

```python
# Use environment variables for configuration
import os

class ConfigurableNode(DoraNodeChild):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = {
            "processing_rate": float(os.getenv("PROCESSING_RATE", "10.0")),
            "output_format": os.getenv("OUTPUT_FORMAT", "json"),
            "debug_mode": os.getenv("DEBUG_MODE", "false").lower() == "true"
        }

    def _source(self):
        return PythonSource(module=__name__)
```

### Monitoring and Debugging

```python
import logging
import time

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def monitoring_main():
    logger = logging.getLogger(__name__)
    node = RuntimeNode(MonitoringNode)
    executor = NodeExecutor(node)

    # Performance metrics
    message_count = 0
    start_time = time.time()

    @executor.register_callback(input_ids="data_stream")
    async def monitored_callback(event: InputMessage) -> None:
        nonlocal message_count
        message_count += 1

        # Log every 100 messages
        if message_count % 100 == 0:
            elapsed = time.time() - start_time
            rate = message_count / elapsed
            logger.info(f"Processed {message_count} messages at {rate:.2f} msg/sec")

        try:
            # Process data
            result = process_data(event.data)
            node.send("output", result)

        except Exception as e:
            logger.error(f"Error processing message {message_count}: {e}")

    executor.start()
```

This README provides a comprehensive guide to using the robot_runtime.dora module effectively for building distributed robotics applications. The examples progress from basic concepts to advanced patterns, showing how to leverage the full power of the Dora integration.
