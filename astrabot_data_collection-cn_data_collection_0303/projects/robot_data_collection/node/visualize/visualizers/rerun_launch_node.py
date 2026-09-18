#!/usr/bin/env python
import rerun as rr
import os
from dora import Node
from robot_common.utils.utils_fn import force_getenv


class RerunLaunchNode:
    """Node to launch the Rerun viewer."""

    def __init__(
        self,
        dashboard_name: str,
        launch_mode: str = "spawn",
        port: int = 9090,
        memory_limit: str = "10%",
        recording_id: str | None = None,
    ):
        """Initialize the RerunLaunchNode.

        Args:
            dashboard_name (str): Name of the Rerun dashboard.
            launch_mode (str): Rerun launch mode. Options: "spawn" or "serve".
                               Defaults to "spawn".
            port (int): Port to use for serve mode. Defaults to 9090.
            memory_limit (str): Memory limit for the Rerun viewer. Defaults to "10%".
            recording_id (str, optional): Recording ID for the Rerun dashboard. Defaults to None.
        """
        rr.init(dashboard_name, recording_id=recording_id)

        match launch_mode:
            case "spawn":
                rr.spawn(memory_limit=memory_limit)
            case "serve":
                rpc_url = rr.serve_grpc(server_memory_limit="1GB")
                print(f"Serving on url: {rpc_url}")
                rr.serve_web_viewer(web_port=port, connect_to=rpc_url)
            case _:
                raise ValueError(
                    f"Invalid launch_mode: {launch_mode}. "
                    "Must be one of 'spawn' or 'serve'."
                )

        self.node = Node()
        print(f"Rerun viewer launched in '{launch_mode}' mode.")
        if launch_mode == "serve":
            print(f"Serving on port {port}")

    def run(self) -> None:
        """
        Keep the node alive.
        This node doesn't process any inputs, it just launches Rerun.
        It can be stopped by sending a "stop" message.
        """
        for event in self.node:
            if event["type"] == "INPUT" and event["id"] == "stop":
                print("[RerunLaunchNode] Received stop signal. Exiting.")
                break
        print("[RerunLaunchNode] Shutting down.")


if __name__ == "__main__":
    # Get configuration from environment variables with defaults
    dashboard_name = os.getenv("DASHBOARD_NAME", "default_rerun_viewer")
    launch_mode = os.getenv("RERUN_LAUNCH_MODE", "spawn")
    port = int(os.getenv("RERUN_PORT", "9090"))
    memory_limit = os.getenv("RERUN_MEMORY_LIMIT", "10%")
    recording_id = force_getenv("RECORDING_ID")

    # Validate launch mode
    if launch_mode not in ["spawn", "serve"]:
        raise ValueError(
            f"Invalid RERUN_LAUNCH_MODE: {launch_mode}. "
            "Must be one of 'spawn' or 'serve'."
        )

    node = RerunLaunchNode(
        dashboard_name=dashboard_name,
        launch_mode=launch_mode,
        port=port,
        memory_limit=memory_limit,
        recording_id=recording_id,
    )
    node.run()
