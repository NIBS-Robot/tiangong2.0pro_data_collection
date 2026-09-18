from robot_runtime.dora import DoraGraph
from robot_runtime.dora_nodes.robot_rpc_node import RobotRpcNodeConfig


def main():
    graph = DoraGraph(name="robot_rpc_example")
    node = RobotRpcNodeConfig(
        id="robot_rpc_node",
        # configs
        server_url="ws://192.168.10.18:7880",
        api_key="devkey",
        api_secret="secret",
        room_name="rpc-room",
        identity="robot-rpc-node",
    )
    graph.add(node)
    graph.build()
    graph.run()


if __name__ == "__main__":
    main()
