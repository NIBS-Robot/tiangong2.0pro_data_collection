import os
import asyncio
import queue
from typing import Literal
from asyncio import Lock

import dora
import pyarrow as pa
from pydantic import BaseModel
from fastmcp import FastMCP
from dataclasses import dataclass
from typing import Any


class IntersectionPoint(BaseModel):
    x: float
    y: float


class VLAInput(BaseModel):
    intersectionPoint: IntersectionPoint
    action_type: Literal["pick", "place"]


@dataclass
class DoraCommand:
    command_type: Literal["rollout_ctrl", "uv_data"]
    data: Any


class VLAMCPServer:
    """
    An asyncio-based class that runs a FastMCP server and a Dora event loop
    concurrently.
    """

    def __init__(self):
        self.node = dora.Node()
        self.policy_mcp = FastMCP("Policy MCP")
        self.vla_input_lock = Lock()
        self.vla_input: VLAInput | None = None
        self.event_loop = None
        # Thread-safe queue for communication between MCP tools and Dora thread
        self.dora_command_queue = queue.Queue()
        self._register_mcp_tools()

    def _register_mcp_tools(self):
        """Registers the class methods as tools with the MCP server."""
        self.policy_mcp.tool(name="pick")(self.pick)
        self.policy_mcp.tool(name="place")(self.place)
        self.policy_mcp.tool(name="stop")(self.stop)

    async def pick(self, x: float, y: float):
        """
        Handles the 'pick' command from the MCP server, updating the shared state.
        """
        print(f"MCP 'pick' called with x={x}, y={y}")
        async with self.vla_input_lock:
            self.vla_input = VLAInput(
                intersectionPoint=IntersectionPoint(x=x, y=y), action_type="pick"
            )
        # Send command to Dora thread via queue
        self.dora_command_queue.put(DoraCommand(command_type="rollout_ctrl", data=True))
        return {"status": "success", "action": "pick", "x": x, "y": y}

    async def place(self, x: float, y: float):
        """
        Handles the 'place' command from the MCP server, updating the shared state.
        """
        print(f"MCP 'place' called with x={x}, y={y}")
        async with self.vla_input_lock:
            self.vla_input = VLAInput(
                intersectionPoint=IntersectionPoint(x=x, y=y), action_type="place"
            )
        # Send command to Dora thread via queue
        self.dora_command_queue.put(DoraCommand(command_type="rollout_ctrl", data=True))
        return {"status": "success", "action": "place", "x": x, "y": y}

    async def stop(self):
        """Stop rollout"""
        print("Stopping rollout")
        # Send command to Dora thread via queue
        self.dora_command_queue.put(
            DoraCommand(command_type="rollout_ctrl", data=False)
        )
        return {"status": "success", "action": "stop"}

    def _dora_event_loop(self):
        """
        The blocking Dora event loop. This will be run in a separate thread.
        """
        print("[MCP Server Node] Spinning for Dora events...")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    # Handle tick events
                    if self.event_loop and not self.event_loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self.handle_dora_tick(), self.event_loop
                        )

                    # Process any pending commands from the queue
                    self._process_dora_commands()

            elif event["type"] == "STOP":
                print("Received stop signal. Exiting.")
                break

    def _process_dora_commands(self):
        """Process commands from the MCP tools"""
        while not self.dora_command_queue.empty():
            try:
                command = self.dora_command_queue.get_nowait()
                if command.command_type == "rollout_ctrl":
                    self.node.send_output("rollout_ctrl", pa.array([command.data]))
                    # print(f"Sent rollout_ctrl: {command.data}")
                elif command.command_type == "uv_data":
                    self.node.send_output("uv_data", pa.array([command.data]))
                    # print(f"Sent uv_data: {command.data}")
            except queue.Empty:
                break
            except Exception as e:
                print(f"Error processing Dora command: {e}")

    async def handle_dora_tick(self):
        """
        Coroutine to handle the Dora tick event in an async-safe way.
        """
        async with self.vla_input_lock:
            if self.vla_input:
                uv_data_json = self.vla_input.model_dump_json()
                # Send UV data command to queue instead of directly to node
                self.dora_command_queue.put(
                    DoraCommand(command_type="uv_data", data=uv_data_json)
                )
                # print(f"Queued uv_data: {uv_data_json}")

    async def run(self):
        """
        Starts the MCP server and the Dora event loop to run concurrently.
        """
        # Store the current event loop for use in the Dora thread
        self.event_loop = asyncio.get_running_loop()

        host = os.getenv("HOST", "127.0.0.1")
        port = int(os.getenv("PORT", 5000))

        # Run the MCP server as an asyncio task
        server_task = asyncio.create_task(
            self.policy_mcp.run_async(transport="http", host=host, port=port)
        )

        # Run the blocking Dora event loop in a separate thread
        dora_task = asyncio.to_thread(self._dora_event_loop)

        # Wait for both tasks to complete
        await asyncio.gather(server_task, dora_task)


async def main():
    """Main entry point for the script."""
    server = VLAMCPServer()
    await server.run()


if __name__ == "__main__":
    asyncio.run(main())
