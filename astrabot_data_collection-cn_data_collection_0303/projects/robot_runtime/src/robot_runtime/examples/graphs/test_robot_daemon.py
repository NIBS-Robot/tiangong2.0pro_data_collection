#!/usr/bin/env python3

from robot_runtime.dora import (
    DoraGraph,
    DoraNode,
    TimerOutput,
    NodeOutput,
    NodeInput,
    PythonSource,
    DataType,
)
from robot_runtime.dora_nodes.robot_daemon import (
    RobotDaemon,
    TokenServerAuthConfig,
    AuthConfig,
)
import yaml


def main():
    """
    Test graph for RobotDaemon that demonstrates:
    1. Mock sensor nodes publishing data to robot daemon
    2. Robot daemon exposing data to LiveKit
    3. Robot daemon subscribing to LiveKit data and forwarding to mock actuator nodes
    """
    graph = DoraGraph(name="test_robot_daemon")

    # ========================================
    # MOCK SENSOR NODES (Data Producers)
    # ========================================

    # Mock camera node
    camera_output = NodeOutput(name="image", data_type=DataType.IMAGE)
    camera_node = DoraNode(
        id="mock_camera",
        source=PythonSource(module="robot_common.dora_nodes.sensors.webcam_node"),
        inputs=[NodeInput(name="tick", data_type="timer")],
        outputs=[camera_output],
        envs={
            "CAMERA_ID": "0",
            "IMAGE_WIDTH": "640",
            "IMAGE_HEIGHT": "480",
            "FPS": "30",
            "VISUALIZE": "0",
        },
    )
    camera_node.map_inputs({"tick": TimerOutput(interval="millis/33")})  # ~30 FPS

    # Mock sensor data node (IMU, GPS, etc.)
    sensor_data_output = NodeOutput(name="sensor_data", data_type=DataType.RAW)
    position_output = NodeOutput(name="position", data_type=DataType.RAW)
    velocity_output = NodeOutput(name="velocity", data_type=DataType.RAW)
    sensor_node = DoraNode(
        id="mock_sensors",
        source=PythonSource(
            module="robot_data_collection.node.teleop.streaming.fakedata_node"
        ),
        inputs=[NodeInput(name="tick", data_type="timer")],
        outputs=[sensor_data_output, position_output, velocity_output],
        envs={
            "PUBLISH_TYPE": "sensor_data,position,velocity",
        },
    )
    sensor_node.map_inputs({"tick": TimerOutput(interval="millis/100")})  # 10 Hz

    # Mock status node
    status_output = NodeOutput(name="robot_status", data_type=DataType.RAW)
    battery_output = NodeOutput(name="battery_level", data_type=DataType.RAW)
    status_node = DoraNode(
        id="mock_status",
        source=PythonSource(
            module="robot_data_collection.node.teleop.streaming.fakedata_node"
        ),
        inputs=[NodeInput(name="tick", data_type="timer")],
        outputs=[status_output, battery_output],
        envs={
            "PUBLISH_TYPE": "robot_status,battery_level",
        },
    )
    status_node.map_inputs({"tick": TimerOutput(interval="millis/1000")})  # 1 Hz

    # ========================================
    # MOCK ACTUATOR NODES (Command Consumers)
    # ========================================

    # Mock motor controller
    motor_commands_input = NodeInput(name="motor_commands", data_type=DataType.RAW)
    motor_node = DoraNode(
        id="mock_motors",
        source=PythonSource(module="robot_runtime.examples.action_server_node"),
        inputs=[
            NodeInput(name="tick", data_type="timer"),
            motor_commands_input,
        ],
        outputs=[],
    )
    motor_node.map_inputs({"tick": TimerOutput(interval="millis/50")})  # 20 Hz

    # Mock gripper controller
    gripper_commands_input = NodeInput(name="gripper_commands", data_type=DataType.RAW)
    gripper_node = DoraNode(
        id="mock_gripper",
        source=PythonSource(module="robot_runtime.examples.action_server_node"),
        inputs=[
            NodeInput(name="tick", data_type="timer"),
            gripper_commands_input,
        ],
        outputs=[],
    )
    gripper_node.map_inputs({"tick": TimerOutput(interval="millis/100")})  # 10 Hz

    # ========================================
    # ROBOT DAEMON NODE
    # ========================================

    robot_daemon = RobotDaemon(
        id="robot_daemon",
        livekit_url="ws://192.168.10.18:7880",
        auth_config=AuthConfig(
            provider=TokenServerAuthConfig(
                server_ip="192.168.10.18",
                token_port="5000",
                identity="test-robot-daemon",
                room_name="test-robot-room",
            )
        ),
    )

    # Configure robot daemon to expose sensor data to LiveKit
    robot_daemon.expose(
        [
            camera_output,  # Exposes as "video.mock_camera.image" (IMAGE -> video)
            sensor_data_output,  # Exposes as "data.mock_sensors.sensor_data" (RAW -> data)
            position_output,  # Exposes as "data.mock_sensors.position" (RAW -> data)
            velocity_output,  # Exposes as "data.mock_sensors.velocity" (RAW -> data)
            status_output,  # Exposes as "data.mock_status.robot_status" (RAW -> data)
            battery_output,  # Exposes as "data.mock_status.battery_level" (RAW -> data)
        ]
    )

    # Configure robot daemon to subscribe to LiveKit commands and forward to actuators
    robot_daemon.subscribe(
        {
            "motor_commands": motor_commands_input,  # Subscribes to "data.motor_commands" (RAW -> data)
            "gripper_commands": gripper_commands_input,  # Subscribes to "data.gripper_commands" (RAW -> data)
        }
    )

    # Set environment variables for robot daemon configuration
    robot_daemon.envs.update(
        {
            # Observability
            "RUST_LOG": "info,robot_daemon=debug",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://192.168.10.13:4317",
            # Performance tuning
            "TOKIO_WORKER_THREADS": "4",
        }
    )

    # ========================================
    # BUILD GRAPH
    # ========================================

    # Add nodes to graph
    for node in [
        camera_node,
        sensor_node,
        status_node,
        robot_daemon,
        motor_node,
        gripper_node,
    ]:
        graph.add(node)

    # Print graph configuration
    yaml_dict = graph.to_yaml()
    yaml_str = yaml.dump(yaml_dict, sort_keys=False)
    print("=== Robot Daemon Test Graph ===")
    print(yaml_str)
    print("\n=== Graph Summary ===")
    print(f"Nodes: {len(graph.nodes)}")
    print("Data flow: Sensors -> RobotDaemon -> LiveKit -> RobotDaemon -> Actuators")
    print("LiveKit Room: test-robot-room")

    # Build and optionally run
    graph.build()
    # Uncomment to run the graph
    graph.run()


if __name__ == "__main__":
    main()
