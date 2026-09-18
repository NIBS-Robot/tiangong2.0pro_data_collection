"""
LiveKit RPC Dora Node for Robot Skills

This node connects to a LiveKit room and automatically registers RPC methods
for all skills defined in the skill_rpc.py module. It handles automatic
type conversion from JSON payloads to request types.

Environment Variables:
    LIVEKIT_SERVER_URL - LiveKit server URL (e.g., ws://localhost:7880)
    LIVEKIT_API_KEY - LiveKit API key
    LIVEKIT_API_SECRET - LiveKit API secret
    LIVEKIT_ROOM_NAME - Name of the LiveKit room
    LIVEKIT_IDENTITY - Identity for this node (default: robot-rpc-node)

Dora YAML Configuration:
    - id: robot_rpc_node
      custom:
        source: /path/to/robot_rpc_node.py
        inputs:
          stop: keyboard/esc
        outputs:
          - skill_results
        envs:
          LIVEKIT_SERVER_URL: ws://localhost:7880
          LIVEKIT_API_KEY: your_api_key
          LIVEKIT_API_SECRET: your_api_secret
          LIVEKIT_ROOM_NAME: robot-room
          LIVEKIT_IDENTITY: robot-rpc-node
"""

import asyncio
import json
from typing import Type
import pyarrow as pa
from livekit import rtc, api
from loguru import logger

# Import skill definitions
from robot_planning.skill.rpc.skill_rpc import DoraOutput, SkillMeta
from robot_planning.skill.rpc.robot_skills import _RobotSkillBase
from livekit_ext_rpc import ExtRpcService, ExtRpcInvocationData
from robot_runtime.dora.runtime import RuntimeNode, NodeExecutor
from robot_runtime.dora import (
    PythonSource,
    DoraNodeChild,
    NodeOutput,
    NodeInput,
    TimerOutput,
)
from pydantic import Field
from robot_runtime.dora.runtime import InputMessage
from robot_runtime.ros2 import ROSManager


class RobotRpcNodeConfig(DoraNodeChild):
    """Configuration for the Robot RPC node."""

    def _source(self):
        return PythonSource(module="robot_runtime.dora_nodes.robot_rpc_node")

    def _inputs(self):
        return [
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/100")
            )
        ]

    def _outputs(self):
        return [NodeOutput(name="skill_results")]

    server_url: str = Field(description="The URL of the LiveKit server")
    api_key: str = Field(description="The API key for the LiveKit server")
    api_secret: str = Field(description="The API secret for the LiveKit server")
    room_name: str = Field(description="The name of the LiveKit room")
    identity: str = Field(description="The identity for the LiveKit node")


class RobotRPCNode:
    def __init__(self):
        """Initialize the Robot RPC node."""
        # Initialize Dora node
        self.dora_node = RuntimeNode(RobotRpcNodeConfig)
        self.executor = NodeExecutor(self.dora_node)

        # Initialize ROS manager
        ros_manager = ROSManager()
        ros_manager.initialize_and_spin()

        # LiveKit components
        self.room: rtc.Room | None = None
        self.rpc_service: ExtRpcService = ExtRpcService()

        # Skill registry
        self.skill_classes = self._discover_skill_classes()

        logger.info(
            f"Discovered {len(self.skill_classes)} skill classes: {list(self.skill_classes.keys())}"
        )

        # Register callbacks
        @self.executor.register_callback(input_ids="tick")
        def handle_tick(_event: InputMessage):
            """Handle the tick event."""
            # avoid busy logging here
            # logger.info("tick received")

    def _discover_skill_classes(self):
        """Get all skill classes from the registry."""
        # Get all robot skills from the registry
        skill_classes = SkillMeta.get_skills_by_type("robot")
        logger.info(f"Discovered robot skills: {skill_classes}")
        return skill_classes

    def _class_name_to_snake_case(self, name: str) -> str:
        """Convert CamelCase to snake_case."""
        import re

        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()

    async def _create_room_token(self) -> str:
        """Create a LiveKit room token."""
        token = (
            api.AccessToken(
                self.dora_node.config.api_key, self.dora_node.config.api_secret
            )
            .with_identity(self.dora_node.config.identity)
            .with_name(self.dora_node.config.identity)
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=self.dora_node.config.room_name,
                    can_update_own_metadata=True,
                )
            )
        )
        return token.to_jwt()

    def _create_skill_rpc_handler(
        self, skill_class: Type[_RobotSkillBase], method_name: str
    ):
        """Create an RPC handler for a specific skill."""

        async def handler(data: ExtRpcInvocationData) -> bytes:
            try:
                logger.info(f"Received RPC call for {method_name}")

                # Parse JSON payload
                if data.payload:
                    payload_dict = json.loads(data.payload)
                else:
                    payload_dict = {}

                # Create request object with type validation
                request = skill_class.Request(**payload_dict)

                result = await self._execute_skill(skill_class, request, method_name)

                # Send result to Dora output
                self.dora_node.send_output(
                    "skill_results",
                    pa.array(
                        [
                            {
                                "skill": method_name,
                                "caller": data.caller_identity,
                                "success": result.success,
                                "result": result.model_dump(),
                            }
                        ]
                    ),
                )

                # Return serialized response
                return result.model_dump_json().encode("utf-8")

            except Exception as e:
                logger.error(f"Failed to process {method_name} RPC: {e}")
                # Create error response
                return json.dumps({"error": str(e)}).encode("utf-8")

        return handler

    async def _execute_skill(
        self,
        skill_class: Type[_RobotSkillBase],
        request: _RobotSkillBase.Request,
        method_name: str,
    ) -> _RobotSkillBase.Response:
        """
        Execute a skill.
        """
        logger.info(f"Executing skill {method_name} with request: {request}")

        response: skill_class.Response

        dora_outputs: list[DoraOutput]
        response, dora_outputs = await skill_class.execute(request)
        for dora_output in dora_outputs:
            self.dora_node.send_output(dora_output.output_name, dora_output.data)
            # TODO: test if this is needed
            await asyncio.sleep(0.01)

        # Return success response
        return response

    async def init(self):
        """Connect to the LiveKit room and register RPC methods."""
        try:
            # Create room token
            token = await self._create_room_token()

            # Create room instance
            self.room = rtc.Room()

            self.rpc_service.setup_room(self.room)

            # Register RPC methods for all discovered skills
            for class_name, skill_class in self.skill_classes.items():
                method_name = skill_class.skill_rpc_name
                handler = self._create_skill_rpc_handler(skill_class, method_name)
                self.rpc_service.register_method(method_name, handler)
                logger.info(f"Registered RPC method: {method_name}")

            # Connect to room
            await self.room.connect(self.dora_node.config.server_url, token)

            await self.rpc_service.set_local_methods()
            logger.info(
                f"Successfully registered {len(self.skill_classes)} RPC methods"
            )

        except Exception as e:
            logger.error(f"Failed to connect to LiveKit room: {e}")
            raise

    async def run(self):
        """Main run loop for the Dora node."""
        try:
            # Connect to LiveKit room
            await self.init()

            logger.info("Robot RPC Node started successfully")

            await self.executor.spin()

        except Exception as e:
            logger.error(f"Error in run loop: {e}")
        finally:
            await self.cleanup()

    async def cleanup(self):
        """Clean up resources."""
        try:
            # Shutdown ROS manager
            ros_manager = ROSManager()
            ros_manager.shutdown()

            if self.room:
                await self.room.disconnect()
                logger.info("Disconnected from LiveKit room")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


def main():
    """Main entry point for the Dora node."""

    async def async_main():
        node = RobotRPCNode()
        await node.run()

    # Run the async main function
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
