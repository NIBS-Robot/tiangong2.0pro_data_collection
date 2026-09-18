from typing import overload
from pydantic import BaseModel, Field, field_validator, field_serializer
from robot_runtime.dora.node import BaseNode, DoraAction
from datetime import datetime
from pathlib import Path
import subprocess
import yaml
import shutil


class DoraGraph(BaseModel):
    """The dora graph abstraction."""

    name: str = Field(description="The name of the graph", default="graph")
    nodes: list[BaseNode] | dict[str, BaseNode] = Field(
        default_factory=dict, description="The nodes of the graph"
    )
    global_envs: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables that are available to all nodes",
    )

    @field_validator("nodes")
    def validate_nodes(cls, nodes: list[BaseNode] | dict[str, BaseNode]):
        """Convert list to dict if needed and validate node ids are unique"""
        if isinstance(nodes, list):
            nodes = {node.id: node for node in nodes}

        if len(nodes) != len(set(nodes.keys())):
            raise ValueError("Node ids must be unique")
        return nodes

    @field_serializer("nodes")
    def serialize_nodes(self, nodes, _info):
        """Serialize on the actual node types."""
        return {k: v.model_dump() for k, v in nodes.items()}

    def model_post_init(self, __context):
        self._built: bool = False  # can only run after build
        self._graph_path: Path = Path(
            f"{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        )
        self._config_path: Path = Path(f"/tmp/dora_config/{self._graph_path.name}")

    @overload
    def add(self, node: BaseNode): ...

    @overload
    def add(self, nodes: list[BaseNode]): ...

    def add(self, nodes: list[BaseNode] | BaseNode):
        """Add a node or nodes to the graph.

        Args:
            nodes: A single node or a list of nodes.

        Raises:
            ValueError: If the node already exists.
        """
        if isinstance(nodes, BaseNode):
            self._add_single_node(nodes)
        else:
            for node in nodes:
                self._add_single_node(node)

    def to_yaml(self) -> dict:
        """Convert the graph to a dictionary of strings.

        Raises:
            RuntimeError: If the graph is not ready to run.
        """
        return {
            "nodes": [item for node in self.nodes.values() for item in node.to_yaml()]
        }

    def run(self):
        """Create yaml, write to file, and run the graph."""
        if not self._built:
            self.build()
        yaml_dict = self.to_yaml()
        self._graph_path.write_text(yaml.dump(yaml_dict, indent=2, sort_keys=False))

        import ipdb

        ipdb.set_trace()

        subprocess.run(["dora", "run", str(self._graph_path)])

    def build(self):
        """Build all nodes in the graph and prepare the config file."""
        if self._built:
            raise RuntimeError("Graph already built")
        self._prepare_config()

        # prepare action router
        action_router = next(
            (node for node in self.nodes.values() if isinstance(node, DoraAction)), None
        )

        for node in self.nodes.values():
            node.build(action_router)
        self._built = True

    def _add_single_node(self, node: BaseNode):
        """Add a single node to the graph.

        Args:
            node: The node to add.

        Raises:
            ValueError: If the node already exists.
        """
        if node.id in self.nodes:
            raise ValueError(f"Node {node.id} already exists")
        self.nodes[node.id] = node

    def _prepare_config(self):
        """Prepare the config file for the graph."""
        # Create config file path
        for node in self.nodes.values():
            node.pass_envs(self.global_envs, self._config_path)

        if self._config_path.exists():
            raise FileExistsError(f"Config file {self._config_path} already exists")
        self._config_path.mkdir(parents=True, exist_ok=True)
        # root config
        (self._config_path / "graph.json").write_text(self.model_dump_json(indent=2))
        # node specific config
        for node in self.nodes.values():
            node.write_config(self._config_path)

    def __del__(self):
        """Clean up runtime files"""
        if self._graph_path and self._graph_path.exists():
            self._graph_path.unlink()

        if self._config_path and self._config_path.exists():
            shutil.rmtree(self._config_path)
