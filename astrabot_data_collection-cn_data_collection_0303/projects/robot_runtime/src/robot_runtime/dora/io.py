from typing import Optional, Literal, TYPE_CHECKING, Union, overload
from pydantic import BaseModel, Field, field_validator
import logging
from enum import Enum

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from robot_runtime.dora.node import BaseNode, NodeGroup, DoraNode


class DataType(str, Enum):
    """The type of the data."""

    RAW = "raw"
    SCALAR = "scalar"
    ARRAY = "array"
    DICT = "dict"
    IMAGE = "image"
    # TODO: timer -> signal
    TIMER = "timer"


OutputType = Literal["timer", "node"]


class BaseIO(BaseModel):
    data_type: DataType | str = Field(
        description="The type of the output", default=DataType.RAW
    )

    def model_post_init(self, __context):
        if isinstance(self.data_type, str):
            self.data_type = DataType(self.data_type)

        super().model_post_init(__context)


class BaseOutput(BaseIO):
    output_type: OutputType = Field(description="The type of the output")

    @overload
    def with_sinks(self, nodes: list["BaseNode"], key: str) -> "BaseOutput": ...

    @overload
    def with_sinks(self, sinks: list["Input"]) -> "BaseOutput": ...

    def with_sinks(
        self,
        sinks: list["Input"] | None = None,
        nodes: list["BaseNode"] | None = None,
        key: str = "",
    ) -> "BaseOutput":
        """Map output to inputs

        Args:
            sinks: The input or list of inputs to map to.
        """
        if sinks is not None:
            for sink in sinks:
                sink.with_source(self)
        elif nodes is not None:
            if not key:
                raise RuntimeError("sinks received node with no key specified")

            for node in nodes:
                if node.inputs.get(key):
                    node.inputs[key].with_source(self)
                else:
                    raise RuntimeError(f"Node {node} has no input of name {key}")
        else:
            raise RuntimeError("Either sink or node must be specified!")

        return self

    @property
    def source_name(self) -> str:
        raise NotImplementedError("Subclass must implement this method")


class NodeOutput(BaseOutput):
    """Output from a specific node"""

    name: str = Field(description="The name of the output")
    description: Optional[str] = Field(
        default=None, description="The description of the output"
    )

    # don't modify on init
    output_type: Literal["node"] = Field(
        description="The type of the output", default="node", init=False
    )

    @field_validator("data_type")
    def validate_not_timer(cls, v: DataType) -> DataType:
        if v == "timer":
            raise ValueError("Timer outputs are not allowed for node outputs")
        return v

    def model_post_init(self, __context):
        self._parent_node: Optional[BaseNode] = None

    @property
    def parent_node(self) -> Optional["BaseNode"]:
        """The parent node of the output.
        This is the node that the output belongs to.
        """
        return self._parent_node

    @parent_node.setter
    def parent_node(self, parent_node: "BaseNode"):
        if self._parent_node is not None:
            raise ValueError("Parent node already set")
        self._parent_node = parent_node

    def with_parent(self, parent_node: "DoraNode") -> "NodeOutput":
        """Set the parent node of the output.

        Args:
            parent_node: The parent node to set.

        Returns:
            The output itself for API chaining.
        """
        parent_node.with_output(self)
        return self

    @property
    def source_name(self) -> str:
        if self.parent_node is None:
            raise ValueError("Parent node not set")

        return f"{self.parent_node.id}/{self.name}"


class TimerOutput(BaseOutput):
    """Dora timer output"""

    interval: str = Field(description="The interval of the timer", default="millis/100")

    # don't modify on init
    output_type: Literal["timer"] = Field(
        description="The type of the output", default="timer", init=False
    )
    data_type: DataType = Field(
        description="The type of the data", default=DataType.TIMER, init=False
    )

    @property
    def source_name(self) -> str:
        return f"dora/timer/{self.interval}"


Output = Union[NodeOutput, TimerOutput]


class BaseInput(BaseIO):
    name: str = Field(description="The name of the input")
    description: Optional[str] = Field(
        default=None, description="The description of the input"
    )


class NodeInput(BaseInput):
    """Input from a specific node"""

    prefix: str = Field(description="The prefix of the input", default="")

    def model_post_init(self, __context):
        self._parent_node: Optional[BaseNode] = None
        self._source: Optional[Output] = None

    def with_source(self, source: Output) -> "BaseInput":
        """Helper method to map the input to an output.

        Args:
            source: The output to map to.

        Returns:
            The input itself for API chaining.
        """
        self.source = source
        return self

    @property
    def graph_name(self) -> str:
        """The name of the input in the graph."""
        if self.prefix:
            return f"{self.prefix}.{self.name}"
        else:
            return self.name

    @property
    def parent_node(self) -> Optional["BaseNode"]:
        """The parent node of the input.
        This is the node that the input belongs to.
        """
        return self._parent_node

    @parent_node.setter
    def parent_node(self, parent_node: "BaseNode"):
        if self._parent_node is not None:
            raise ValueError("Parent node already set")
        self._parent_node = parent_node

    def with_parent(self, parent_node: "DoraNode") -> "NodeInput":
        """Set the parent node of the input.

        Args:
            parent_node: The parent node to set.

        Returns:
            The input itself for API chaining.

        TODO: metaclass implementation?
        """
        parent_node.with_output(self)
        return self

    @property
    def source(self) -> Optional[BaseOutput]:
        """The source of the input.
        This is the output that the input is connected to.
        """
        return self._source

    @source.setter
    def source(self, source: BaseOutput):
        if self._source is not None:
            raise ValueError("Source already set")

        if self.data_type != source.data_type:
            msg = f"Data type {source.data_type} of source does not match the data type {self.data_type} of the input {self.name}"
            logger.warning(msg)
            # raise ValueError(msg)

        self._source = source


class GroupInput(BaseInput):
    """Input for nodegroup.

    A group input can have one or more outputs
    """

    inputs: list[NodeInput] = Field(
        description="list of all inputs the group input should connect to",
        default_factory=list,
    )

    def model_post_init(self, __context):
        self._parent_group: Optional[NodeGroup] = None
        self._source: Optional[Output] = None

    @property
    def parent_group(self) -> Optional["NodeGroup"]:
        """The parent node of the output.

        This is the node that the output belongs to.
        """
        return self._parent_group

    @parent_group.setter
    def parent_group(self, parent_group: "NodeGroup"):
        if self._parent_group is not None:
            raise ValueError("Parent group already set")
        self._parent_group = parent_group

    @property
    def source(self) -> Optional[BaseOutput]:
        """The source of the input.

        This is the output that the input is connected to.
        """
        return self._source

    @source.setter
    def source(self, source: BaseOutput):
        if self._source is not None:
            raise ValueError("Source already set")

        if self.data_type != source.data_type:
            raise ValueError(
                f"Data type of source {source} does not match the data type of the input {self.name}"
            )
        self._source = source

        # propagate source
        self._propagate_source()

    def with_source(self, source: Output) -> "GroupInput":
        """Map to output.

        Args:
            source: The output to map to.

        Returns:
            The group input itself for API chaining.
        """
        self.source = source
        return self

    def with_sink(self, sink: NodeInput | list[NodeInput]) -> "GroupInput":
        """Map to downstream inputs.

        Args:
            sink: The input or list of inputs to map to.

        Returns:
            The group input itself for API chaining.
        """
        if isinstance(sink, NodeInput):
            sink = [sink]

        if not set([id(i.source) for i in sink]).issubset({id(None), id(self.source)}):
            raise RuntimeError(
                "Input(s) have been sourced to a different output already!"
            )

        self.inputs.extend(sink)
        self._propagate_source()
        return self

    def _propagate_source(self):
        if self._source is None:
            return
        for i in self.inputs:
            if i.source is None:
                i.source = self._source


Input = Union[NodeInput, GroupInput]
