from pydantic import BaseModel, Field, field_serializer, ConfigDict
from robot_runtime.dora.io import NodeInput, NodeOutput, Output, Input, GroupInput
from robot_runtime.dora.source import Source, RustSource
from pathlib import Path
from typing import Optional
from abc import abstractmethod


class BaseNode(BaseModel):
    """Base abstract type for nodes."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(description="The id of the node")

    inputs: dict[str, Input] | list[Input] = Field(
        default_factory=dict, description="The inputs of the node"
    )
    outputs: dict[str, Output] | list[Output] = Field(
        default_factory=dict, description="The outputs of the node"
    )

    def model_post_init(self, __context):
        """Convert list to dict."""
        self._populate_fields()
        if isinstance(self.inputs, list):
            self.inputs: dict[str, Input] = {i.name: i for i in self.inputs}
        if isinstance(self.outputs, list):
            self.outputs: dict[str, Output] = {o.name: o for o in self.outputs}

    def _populate_fields(self):
        """Cheat method to assign 'default' value for fields without ruining serialization."""
        pass

    def is_ready(self) -> bool:
        """Check if the node is ready to run."""
        try:
            self._check_ready()
            return True
        except RuntimeError:
            return False

    def _check_ready(self):
        """Check if the node is ready to run.

        Raises:
            RuntimeError: If the node is not ready to run.
        """
        self._check_inputs_ready()

    def _check_inputs_ready(self):
        """Check if the inputs of the node are ready."""
        for input in self.inputs.values():
            if input.source is None:
                error_msg = f"Input {input.name} for node {self.id} is not connected"
                raise RuntimeError(error_msg)

    def to_yaml(self) -> list[dict]:
        """Convert node to output yaml.

        Returns:
        list of dora nodes
        """
        raise NotImplementedError("Subclass must implement this method")

    def write_config(self, path: Path = Path(".")):
        """Write the  to a file."""
        raise NotImplementedError("Subclass must implement this method")

    def pass_envs(self, envs: dict[str, str], config_path: Path):
        """Pass environment variables to the node."""
        raise NotImplementedError("Subclass must implement this method")

    def build(self, action_router: "DoraAction|None" = None):
        """Build the node.

        Args:
            action_router: The action router node.
        """
        raise NotImplementedError("Subclass must implement this method")


class DoraNode(BaseNode):
    """Barebone dora node."""

    envs: dict[str, str | int | float | bool] = Field(
        default_factory=dict, description="The environment variables for the node"
    )
    source: Source = Field(description="The source of the node")

    def model_post_init(self, __context):
        """Set the parent node for the inputs and outputs."""
        super().model_post_init(__context)
        for input in self.inputs.values():
            if input.parent_node is None:
                input.parent_node = self
        for output in self.outputs.values():
            if output.parent_node is None:
                output.parent_node = self

    def with_input(self, input: Input) -> "DoraNode":
        """Add an input to the node.

        Args:
            input: The input to add.

        Returns:
            The node itself for API chaining.
        """
        if input.name in self.inputs:
            raise ValueError(f"Input {input.name} already exists in node {self.id}")
        self.inputs[input.name] = input
        self.inputs[input.name].parent_node = self
        return self

    def with_output(self, output: Output) -> "DoraNode":
        """Add an output to the node.

        Args:
            output: The output to add.

        Returns:
            The node itself for API chaining.
        """
        if output.name in self.outputs:
            raise ValueError(f"Output {output.name} already exists in node {self.id}")
        self.outputs[output.name] = output
        self.outputs[output.name].parent_node = self
        return self

    def _check_ready(self):
        """Check if the node is ready to run.

        Raises:
            RuntimeError: If the node is not ready to run.
        """
        super()._check_ready()
        for input in self.inputs.values():
            if input.parent_node is not self:
                raise RuntimeError(
                    f"Input {input.name} does not belong to node {self.id}"
                )

        for output in self.outputs.values():
            if output.parent_node is not self:
                raise RuntimeError(
                    f"Output {output.name} does not belong to node {self.id}"
                )

    def to_yaml(self) -> list[dict]:
        """Convert the node to a dictionary of strings.

        Raises:
            RuntimeError: If the node is not ready to run.
        """
        self._check_ready()
        return [
            {
                "id": self.id,
                "custom": {
                    "source": str(self.source.path),
                    "inputs": self._yaml_inputs(),
                    "outputs": [output.name for output in self.outputs.values()],
                    "envs": self.envs,
                },
            }
        ]

    def write_config(self, path: Path = Path(".")):
        """Write the node config to a file."""
        if not path.exists():
            raise FileNotFoundError(f"Path {path} does not exist")
        (path / f"{self.id}.json").write_text(self.model_dump_json(indent=2))

    def write_model(self, path: Path = Path(".")):
        """Write the model to a file."""
        self.write_config(path)

    def pass_envs(self, envs: dict[str, str], config_path: Path):
        """Pass environment variables to the node."""
        self.envs.update(envs)
        self.envs["DORA_GRAPH_CONFIG_PATH"] = str(config_path)
        self.envs["DORA_NODE_ID"] = self.id

    def build(self, action_router: "DoraAction|None" = None):
        """Build the node.

        Args:
            action_router: The action router node.
        """
        self.source.build()
        if action_router is not None:
            action_router.connect(self)

    def map_inputs(self, mapping: dict[str, Output]):
        """Map the inputs of the node to the outputs of the node.

        Raises:
            ValueError: If the mapping is not valid.
        """
        for name, output in mapping.items():
            if name not in self.inputs:
                raise ValueError(f"Input {name} not found in node {self.id}")
            self.inputs[name].source = output

    def _yaml_inputs(self) -> dict[str, str]:
        """Convert the inputs of the node to a dictionary of strings."""
        return {
            input.graph_name: input.source.source_name for input in self.inputs.values()
        }


class DoraAction(DoraNode):
    """Dora action router node.

    This node is used to route action messages between nodes.
    """

    source: RustSource = Field(
        description="The source of the node",
        default_factory=lambda: RustSource(exe_name="dora_action"),
    )
    id: str = Field(
        description="The id of the node",
        default="_dora_action_router",
    )

    def build(self, action_router: "DoraAction|None" = None):
        """Build the action router node.

        NOTE: overwritten to prevent connect to self.
        """
        self.source.build()

    def connect(self, node: DoraNode):
        """Connect the node to the action router."""
        if f"_action.{node.id}" in self.outputs:
            raise ValueError(f"Node {node.id} already connected to action router")

        node.with_input(
            NodeInput(name="_action_in").with_source(
                NodeOutput(name=f"_action.{node.id}").with_parent(self)
            )
        )
        self.with_input(
            NodeInput(name=f"_action.{node.id}").with_source(
                NodeOutput(name="_action_out").with_parent(node)
            )
        )


class NodeGroup(BaseNode):
    """A group of nodes that act as a single node in the graph.

    Can be used to group nodes with fixed connections. E.g. robot node that contains several cameras and controllers.
    """

    nodes: list[BaseNode] | dict[str, BaseNode] = Field(
        description="The nodes in the group", default_factory=dict
    )
    inputs: dict[str, GroupInput] | list[GroupInput] = Field(
        default_factory=dict, description="The inputs of the node"
    )
    # TODO: do we need output for nodegroup?
    outputs: dict[str, Output] | list[Output] = Field(
        default_factory=dict, description="The outputs of the node", init=False
    )

    @field_serializer("nodes")
    def serialize_nodes(self, nodes, _info):
        """Serialize on the actual node types."""
        return {k: v.model_dump() for k, v in nodes.items()}

    def model_post_init(self, __context):
        """Post init for node group."""
        super().model_post_init(__context)

        # assign parents
        for input in self.inputs.values():
            if input.parent_group is None:
                input.parent_group = self
        for output in self.outputs.values():
            if output.parent_group is None:
                output.parent_group = self

        if isinstance(self.nodes, list):
            self.nodes = {node.id: node for node in self.nodes}

        if len(self.nodes) != len(set(self.nodes.keys())):
            raise ValueError("Node ids must be unique")

    def to_yaml(self) -> list[dict]:
        """Convert the node group to a dictionary of strings.

        Raises:
            RuntimeError: If the node group is not ready to run.
        """
        self._check_ready()
        return [item for node in self.nodes.values() for item in node.to_yaml()]

    def write_config(self, path: Path = Path(".")):
        """Write the node group config to a file."""
        for node in self.nodes.values():
            node.write_config(path)

    def pass_envs(self, envs: dict[str, str], config_path: Path):
        """Pass environment variables to the node group."""
        for node in self.nodes.values():
            node.pass_envs(envs, config_path)

    def build(self, action_router: "DoraAction|None" = None):
        """Build the node group.

        Args:
            action_router: The action router node.
        """
        for node in self.nodes.values():
            node.build(action_router)

    def _check_ready(self):
        """Check if the nodes in the group are ready to run.

        Raises:
            RuntimeError: If the nodes in the group are not ready to run.
        """
        # check that all nodes are ready
        super()._check_ready()
        for node in self.nodes.values():
            node._check_ready()


class DoraNodeChild(DoraNode):
    """Helper to ease the inheritance of DoraNode class."""

    source: Optional[Source] = Field(
        description="The source of the node", init=False, default=None
    )
    inputs: dict[str, Input] | list[Input] = Field(
        default_factory=dict, description="The inputs of the node", init=False
    )
    outputs: dict[str, Output] | list[Output] = Field(
        default_factory=dict, description="The outputs of the node", init=False
    )

    def _populate_fields(self):
        """Populate required fields."""
        self.source = self._source()
        self.inputs = self._inputs()
        self.outputs = self._outputs()

    @abstractmethod
    def _source(self) -> Source:
        raise NotImplementedError()

    @abstractmethod
    def _inputs(self) -> list[Input]:
        raise NotImplementedError()

    @abstractmethod
    def _outputs(self) -> list[Output]:
        raise NotImplementedError()


class NodeGroupChild(NodeGroup):
    """Helper to ease the inheritance of NodeGroup class."""

    nodes: list[BaseNode] | dict[str, BaseNode] = Field(
        description="The nodes in the group", default_factory=dict, init=False
    )
    inputs: dict[str, GroupInput] | list[GroupInput] = Field(
        default_factory=dict, description="The inputs of the group", init=False
    )
    # outputs: dict[str, GroupOutput] | list[GroupOutput] = Field(
    #     default_factory=dict, description="The outputs of the group", init=False
    # )

    def _populate_fields(self):
        """Populate required fields."""
        self.nodes = self._nodes()
        self.inputs = self._inputs()
        # self.outputs = self._outputs()

    @abstractmethod
    def _nodes(self) -> list[BaseNode]:
        raise NotImplementedError()

    @abstractmethod
    def _inputs(self) -> list[GroupInput]:
        raise NotImplementedError()

    # NOTE: do we need output?
    # @abstractmethod
    # def _outputs(self) -> list[GroupOutput]:
    #     raise NotImplementedError()
