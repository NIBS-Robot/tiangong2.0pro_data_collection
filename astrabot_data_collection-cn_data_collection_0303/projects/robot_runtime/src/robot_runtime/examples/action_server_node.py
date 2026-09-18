from robot_runtime.dora import (
    DoraNodeChild,
    NodeInput,
    TimerOutput,
    PythonSource,
    DataType,
)
from robot_runtime.dora.runtime import (
    NodeExecutor,
    RuntimeNode,
    InputMessage,
    ActionMessage,
)
import pyarrow as pa


class ActionServerNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [
            NodeInput(name="tick", data_type="timer").with_source(
                TimerOutput(interval="millis/1000")
            )
        ]

    def _outputs(self):
        return []


def main():
    node = RuntimeNode(ActionServerNode)
    executor = NodeExecutor(node)

    @node.action_method(method_name="hello")
    async def hello(msg: ActionMessage) -> tuple[pa.Array, DataType]:
        msg = msg.decode_payload()
        if not isinstance(msg, str):
            raise ValueError("Message must be a string")

        return pa.array([f"hello {msg}!"]), DataType.SCALAR

    @executor.register_callback(input_ids="tick")
    async def handle_tick(event: InputMessage) -> None:
        print("tick")

    executor.start()


if __name__ == "__main__":
    main()
