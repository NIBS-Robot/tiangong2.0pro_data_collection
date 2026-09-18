from robot_runtime.dora import DoraGraph
from robot_runtime.examples.ros_server_node import ROSServerNode

from robot_runtime.dora_nodes.robot_daemon import (
    RobotDaemon,
    TokenServerAuthConfig,
    AuthConfig,
)


def main():
    ros = ROSServerNode(id="ros")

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
        skill_map={
            "robot.AddTwoInts": "ros",
            "robot.MoveToGoal": "ros",
        },
    )

    robot_daemon.expose(
        [
            ros.outputs["robot-status"],
        ]
    )

    robot_daemon.envs.update(
        {
            # Observability
            "RUST_LOG": "info,robot_daemon=debug",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://192.168.10.13:4317",
            # Performance tuning
            "TOKIO_WORKER_THREADS": "4",
        }
    )

    graph = DoraGraph(name="test_robotd_ros", nodes=[robot_daemon, ros])
    graph.build()
    graph.run()


if __name__ == "__main__":
    main()
