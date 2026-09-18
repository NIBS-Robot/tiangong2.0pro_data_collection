from dataclasses import dataclass, field
from typing import Callable, Any
from abc import abstractmethod, ABC
from enum import IntEnum
from robot_common.skills.skill_metadata import SkillMetadata
from pathlib import Path
from overrides import override
from uuid import UUID


class NodeState(IntEnum):
    SUCCESS = 0
    FAILURE = 1
    RUNNING = 2
    INACTIVE = 3


@dataclass
class Node(ABC):
    id: UUID
    name: str

    def __post_init__(self) -> None:
        """Post-initialization hook to set runtime variables"""
        self.state: NodeState = NodeState.INACTIVE

    @abstractmethod
    def tick(self, verbose: bool = False) -> tuple[NodeState, int]:
        """Tick the node, return the state of **SELF** and the index of the current running leaf node"""
        raise NotImplementedError("Node is an abstract class")

    def reset(self) -> None:
        """Reset the node"""
        self.state = NodeState.INACTIVE

    def to_dict(self) -> dict:
        """Convert the node to a yaml dictionary"""
        return {
            "id": str(self.id),
            "name": self.name,
        }


@dataclass(kw_only=True)
class SequenceNode(Node):
    """
    A sequence node is a node that runs its children nodes in sequence.
    It returns success if all children return success, otherwise it returns failure.
    """

    children: list[Node]
    _current_index: int = field(default_factory=lambda: 0)

    @override
    def tick(self, verbose: bool = False) -> tuple[NodeState, int]:
        """Tick the node, return the state of the node and the index of the current running leaf node"""
        if not self.children:
            raise ValueError("Sequence node has no children")

        self.state = NodeState.RUNNING

        # tick the current child node
        state, index = self.children[self._current_index].tick()
        match state:
            case NodeState.SUCCESS:
                self._current_index += 1
                if self._current_index >= len(self.children):
                    self.state = NodeState.SUCCESS
            case NodeState.FAILURE:
                self.state = NodeState.FAILURE
            case NodeState.RUNNING:
                pass
            case _:
                raise ValueError(f"Invalid node state: {state}")
        return self.state, index

    @override
    def reset(self) -> None:
        super().reset()
        self._current_index = 0
        for child in self.children:
            child.reset()

    @override
    def to_dict(self) -> dict:
        data = super().to_dict()
        data.update(
            {
                "type": "Sequence",
                "children": [child.to_dict() for child in self.children],
            }
        )
        return data


@dataclass(kw_only=True)
class SelectorNode(Node):
    """
    A selector node is a node that runs its children nodes in sequence until one of them returns success.
    """

    children: list[Node]
    _current_index: int = field(default_factory=lambda: 0)

    @override
    def tick(self, verbose: bool = False) -> tuple[NodeState, int]:
        """Tick the node, return the state of the node"""
        # if the selector is empty, return failure
        if self._current_index >= len(self.children):
            self.state = NodeState.FAILURE
            return self.state, self.id

        self.state = NodeState.RUNNING
        state, index = self.children[self._current_index].tick(verbose)
        match state:
            case NodeState.FAILURE:
                self._current_index += 1
                if self._current_index >= len(self.children):
                    self.state = NodeState.FAILURE
            case NodeState.SUCCESS:
                self.state = NodeState.SUCCESS
            case NodeState.RUNNING:
                pass
            case _:
                raise ValueError(f"Invalid node state: {state}")
        return self.state, index

    @override
    def reset(self) -> None:
        super().reset()
        self._current_index = 0
        for child in self.children:
            child.reset()

    @override
    def to_dict(self) -> dict:
        data = super().to_dict()
        data.update(
            {
                "type": "Selector",
                "children": [child.to_dict() for child in self.children],
            }
        )
        return data


@dataclass(kw_only=True)
class ActionNode(Node):
    """
    An action node is a node that runs an action.
    It returns success if the action is successful, otherwise it returns failure.
    """

    params: dict[str, Any] = field(default_factory=dict)
    _callback: Callable[..., NodeState] = field(
        default_factory=lambda: lambda: NodeState.SUCCESS
    )

    def set_callback(self, callback: Callable[..., NodeState]) -> None:
        """Set the callback for the node"""
        self._callback = callback

    @override
    def tick(self, verbose: bool = False) -> tuple[NodeState, int]:
        """Tick the node, return the state of the node"""
        self.state = self._callback(**self.params)
        if self.state not in [NodeState.SUCCESS, NodeState.FAILURE, NodeState.RUNNING]:
            raise ValueError(f"Invalid node state: {self.state}")
        return self.state, self.id

    @override
    def to_dict(self) -> dict:
        data = super().to_dict()
        data.update(
            {
                "type": "Action",
                "params": self.params,
            }
        )
        return data


@dataclass(kw_only=True)
class SkillNode(ActionNode):
    """
    A skill node is a node that runs a skill.
    It returns success if the skill is successful, otherwise it returns failure.
    """

    meta: SkillMetadata | Path | dict

    @override
    def __post_init__(self) -> None:
        """Post-initialization hook to handle meta path or dict"""
        super().__post_init__()
        if isinstance(self.meta, Path):
            self.meta = SkillMetadata.from_yaml(self.meta)
        elif isinstance(self.meta, dict):
            self.meta = SkillMetadata(**self.meta)  # type: ignore
        elif not isinstance(self.meta, SkillMetadata):
            raise ValueError(f"Invalid meta type: {type(self.meta)}")

    @override
    def to_dict(self) -> dict:
        data = super().to_dict()
        data.update(
            {
                "type": "Skill",
                "meta": self.meta.to_dict(),
            }
        )
        return data


def get_node_type(node_type: str) -> type[Node]:
    """Get the node type from the string"""
    node_type = node_type.lower()
    match node_type:
        case "sequence":
            return SequenceNode
        case "selector":
            return SelectorNode
        case "action":
            return ActionNode
        case "skill":
            return SkillNode
        case _:
            raise ValueError(f"Invalid node type: {node_type}")
