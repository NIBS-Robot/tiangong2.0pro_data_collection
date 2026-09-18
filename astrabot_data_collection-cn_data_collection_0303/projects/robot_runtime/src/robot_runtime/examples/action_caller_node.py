from robot_runtime.dora import (
    DoraNodeChild,
    NodeInput,
    TimerOutput,
    PythonSource,
)
from robot_runtime.dora.runtime import NodeExecutor, RuntimeNode, InputMessage
from robot_runtime.dora import DataType


class ActionCallerNode(DoraNodeChild):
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
    node = RuntimeNode(ActionCallerNode)
    executor = NodeExecutor(node)

    @executor.register_callback(input_ids="tick")
    async def handle_tick(event: InputMessage) -> None:
        response = await node.perform_action(
            method_name="hello",
            payload="caller",
            payload_type=DataType.SCALAR,
            receiver_id="server",
        )
        if response is not None:
            print("tick response: ", response.payload)
        else:
            print("tick response: None")

    executor.start()


if __name__ == "__main__":
    main()
