#!/usr/bin/env python3

from robot_runtime.dora import (
    DoraAction,
    RustSource,
    Input,
    NodeOutput,
    NodeInput,
    DataType,
)
from typing import overload, Literal
from pydantic import Field, BaseModel


class TokenServerAuthConfig(BaseModel):
    type: Literal["token_server"] = Field(
        description="The type of authentication to use",
        default="token_server",
        init=False,
    )
    server_ip: str = Field(description="The IP address of the token server")
    token_port: str = Field(description="The port of the token server", default="3000")
    identity: str = Field(
        description="The identity of the robot",
    )
    room_name: str = Field(
        description="The name of the room to join",
    )


class MothershipAuthConfig(BaseModel):
    type: Literal["mothership"] = Field(
        description="The type of authentication to use",
        default="mothership",
        init=False,
    )
    mothership_url: str = Field(
        description="The URL of the mothership",
    )
    username: str = Field(
        description="The username of the robot",
    )
    password: str = Field(
        description="The password of the robot",
    )
    fleet_id: str = Field(
        description="The fleet ID of the robot",
    )
    robot_id: str = Field(
        description="The ID of the robot",
    )


class AuthConfig(BaseModel):
    provider: TokenServerAuthConfig | MothershipAuthConfig = Field(
        description="The authentication provider",
        discriminator="type",
    )


class RobotDaemon(DoraAction):
    source: RustSource = Field(
        description="The source of the node",
        default=RustSource(exe_name="robot_daemon"),
        init=False,
    )
    inputs: dict[str, Input] = Field(default_factory=dict, init=False)
    outputs: dict[str, NodeOutput] = Field(default_factory=dict, init=False)

    # configs
    livekit_url: str = Field(
        description="The URL of the livekit server",
    )

    auth_config: AuthConfig = Field(
        description="The authentication configuration",
    )

    skill_map: dict[str, str] = Field(
        default_factory=dict,
        description="The {skill name : node id} map",
    )

    def _map_data_type(self, data_type: DataType) -> str:
        match data_type:
            case DataType.IMAGE:
                return "video"

            case _:
                return "data"

    @overload
    def expose(self, outputs: list[NodeOutput]):
        """Expose a list of outputs to the robot daemon.

        The output naming logic is: <data_type>.<node_name>.<output_name>

        Args:
            outputs: The outputs to expose.
        """
        ...

    @overload
    def expose(self, outputs: dict[str, NodeOutput]):
        """Expose a dictionary of outputs to the robot daemon.

        The output naming logic is: <data_type>.<output_key>

        Args:
            outputs: The outputs to expose.
        """
        ...

    def expose(self, outputs: list[NodeOutput] | dict[str, NodeOutput]):
        """Expose the outputs to the robot daemon."""
        names: list[str] = []
        if isinstance(outputs, list):
            names = [
                f"{self._map_data_type(o.data_type)}.{o.parent_node.id}.{o.name}"
                for o in outputs
            ]
        elif isinstance(outputs, dict):
            names = [
                f"{self._map_data_type(o.data_type)}.{o.name}" for o in outputs.values()
            ]
            outputs: list[NodeOutput] = outputs.values()
        else:
            raise ValueError("Invalid outputs type")

        for name, output in zip(names, outputs):
            self.with_input(
                NodeInput(name=name, data_type=output.data_type).with_source(output)
            )

    def subscribe(self, sinks: dict[str, Input]):
        """Subscribe to the inputs of the robot daemon.

        Naming logic: <data_type>.<key>

        Args:
            sinks: The inputs to subscribe to.
        """
        for name, sink in sinks.items():
            self.with_output(
                NodeOutput(
                    name=f"{self._map_data_type(sink.data_type)}.{name}",
                    data_type=sink.data_type,
                ).with_sinks([sink])
            )
