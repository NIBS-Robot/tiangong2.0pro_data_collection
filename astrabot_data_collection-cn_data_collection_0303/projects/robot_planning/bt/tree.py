import yaml
from robot_planning.bt.node import (
    Node,
    SequenceNode,
    SelectorNode,
    ActionNode,
    SkillNode,
    get_node_type,
)
from robot_planning.bt.node import NodeState
from robot_common.skills.skill_metadata import SkillMetadata
from robot_planning.bt.validator import validate_bt
from pathlib import Path
from rich.tree import Tree
from rich.console import Console
from rich.text import Text
from uuid import UUID, uuid4


class BehaviorTree:
    def __init__(self, bt_description: dict | str):
        data: dict = validate_bt(bt_description, is_path=False)[0][0]
        self._nodes: dict[UUID, Node] = {}
        self._root: Node = self._build_node(data["root"])
        self._current_node_id: UUID = self._root.id
        self._execution_history: list[tuple[NodeState, UUID]] = []
        self._tree_state: NodeState = NodeState.INACTIVE

    @property
    def running(self) -> bool:
        """Check if the tree is running"""
        return self._root.state == NodeState.RUNNING

    @property
    def root(self) -> Node:
        return self._root

    @property
    def nodes(self) -> dict[UUID, Node]:
        return self._nodes

    @property
    def execution_history(self) -> list[tuple[NodeState, UUID]]:
        """Get the execution history of the tree

        The execution history is a list of tuples, each containing the state of the node and the id of the node.
        """
        return self._execution_history

    @property
    def current_node(self) -> Node:
        return self._nodes[self._current_node_id]

    @property
    def tree_state(self) -> NodeState:
        """Tree state is the state of the current running node"""
        return self._tree_state

    def __getitem__(self, uid: UUID) -> Node:
        """Get a node from the tree by uid"""
        return self._nodes[uid]

    @classmethod
    def from_file(cls, bt_path: str | Path) -> "BehaviorTree":
        """Build a behavior tree from a file"""
        bt_description = Path(bt_path).read_text()
        return cls(bt_description)

    @classmethod
    def from_skill_ids(
        cls, skill_ids: list[str], skill_dir: str | Path
    ) -> "BehaviorTree":
        """Build a behavior tree from a list of skill ids"""
        skill_dir = Path(skill_dir)
        skill_meta_paths = [skill_dir / f"{skill_id}.yaml" for skill_id in skill_ids]
        node_data = {
            "root": {
                "type": "Sequence",
                "name": "Root",
                "children": [
                    {
                        "type": "Skill",
                        "name": skill_id,
                        "meta": str(skill_meta_path),
                    }
                    for skill_id, skill_meta_path in zip(skill_ids, skill_meta_paths)
                ],
            }
        }
        return cls(node_data)

    def _build_node(self, node_data: dict) -> Node:
        node_type = get_node_type(node_data["type"])
        if node_type == SequenceNode or node_type == SelectorNode:
            node = node_type(
                id=uuid4(),
                name=node_data["name"],
                children=[self._build_node(child) for child in node_data["children"]],  # type: ignore
            )
        elif node_type == ActionNode:
            node = node_type(
                id=uuid4(), name=node_data["name"], params=node_data.get("params", {})
            )
        elif node_type == SkillNode:
            meta_path: Path = Path(node_data["meta"])
            node = node_type(
                id=uuid4(),
                name=node_data["name"],
                meta=SkillMetadata.from_yaml(meta_path),
                params=node_data.get("params", {}),
            )
        else:
            raise ValueError(f"Invalid node type: {node_data['type']}")
        # add node to the nodes dict
        self.nodes[node.id] = node
        return node

    def display(self) -> None:
        """Display the behavior tree using rich library with beautiful formatting"""
        console = Console()

        def _get_node_style_and_icon(node: Node) -> tuple[str, str]:
            """Get the appropriate style and icon for each node type"""
            if type(node) is SequenceNode:
                return "bold blue", "📋"
            elif type(node) is SelectorNode:
                return "bold orange3", "🔀"
            elif type(node) is ActionNode:
                return "bold green", "⚡"
            elif type(node) is SkillNode:
                return "bold yellow", "🔧"
            else:
                return "bold white", "🌳"

        def _build_rich_tree(node: Node, rich_node: Tree | None = None) -> Tree:
            """Recursively build the rich tree structure"""
            style, icon = _get_node_style_and_icon(node)

            # Create the main node label with icon and styling
            node_text = Text()
            node_text.append(f"{icon} ", style="")
            node_text.append(node.name, style=style)

            # Add node type badge
            if type(node) is SequenceNode:
                node_text.append(" [SEQUENCE]", style="dim blue")
            elif type(node) is SelectorNode:
                node_text.append(" [SELECTOR]", style="dim orange3")
            elif type(node) is ActionNode:
                node_text.append(" [ACTION]", style="dim green")
            elif type(node) is SkillNode:
                node_text.append(" [SKILL]", style="dim yellow")

            # Add UUID in a subtle way
            if hasattr(node, "id") and node.id:
                uuid_short = str(node.id)[:8]  # Show first 8 characters of UUID
                node_text.append(f" ({uuid_short})", style="dim white")

            # Create tree node
            if rich_node is None:
                tree = Tree(node_text)
                current_node = tree
            else:
                current_node = rich_node.add(node_text)

            # Add parameters for action nodes
            if isinstance(node, ActionNode) and node.params:
                params_text = Text("📋 params: ", style="dim cyan")
                params_text.append(str(node.params), style="cyan")
                current_node.add(params_text)

            # Add meta for skill nodes
            if isinstance(node, SkillNode) and node.meta:
                meta_text = Text("📋 description: ", style="dim yellow")
                meta_text.append(str(node.meta.skill_description), style="yellow")
                current_node.add(meta_text)

            # Add children for composite nodes
            if hasattr(node, "children") and node.children:
                for child in node.children:
                    _build_rich_tree(child, current_node)

            return tree if rich_node is None else rich_node

        # Build and display the tree
        tree = _build_rich_tree(self.root)
        console.print("\n🌳 Behavior Tree Structure:", style="bold magenta")
        console.print(tree)
        console.print()

    def tick(self) -> tuple[NodeState, UUID]:
        """Tick the tree once"""
        if self.root.state in [NodeState.FAILURE, NodeState.SUCCESS]:
            return self.root.state, self.root.id

        state, current_node_id = self._root.tick()
        self._current_node_id = current_node_id
        self._tree_state = state
        self._execution_history.append((self.current_node.state, current_node_id))
        return state, current_node_id

    def reset(self) -> None:
        """Reset the tree"""
        self._root.reset()
        self._current_node_id = self._root.id
        self._tree_state = NodeState.INACTIVE
        self._execution_history = []

    def tick_until_finished(self) -> None:
        """Tick the tree until it is finished"""
        while self._tree_state not in [NodeState.FAILURE, NodeState.SUCCESS]:
            self.tick()

    def to_dict(self) -> dict:
        """Convert the behavior tree to a dictionary"""
        return {
            "root": self.root.to_dict(),
        }

    def to_yaml(self) -> str:
        """Convert the behavior tree to a yaml string"""
        return yaml.dump(self.to_dict())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    bt = BehaviorTree.from_file(args.data)
    bt.display()
