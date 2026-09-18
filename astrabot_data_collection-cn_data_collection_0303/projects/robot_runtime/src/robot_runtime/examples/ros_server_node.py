from robot_runtime.dora import (
    DoraNodeChild,
    PythonSource,
    NodeInput,
    TimerOutput,
    NodeOutput,
    DataType,
)
from robot_runtime.dora.runtime import (
    NodeExecutor,
    RuntimeNode,
    InputMessage,
    ActionMessage,
)
from robot_runtime.ros2 import ROSManager
from robot_planning.skill.rpc import SkillMeta
from robot_runtime.client import SkillProxy

import pyarrow as pa
import numpy as np
import json


class ROSServerNode(DoraNodeChild):
    def _source(self):
        return PythonSource(module=__name__)

    def _inputs(self):
        return [
            NodeInput(name="tick", data_type=DataType.TIMER).with_source(
                TimerOutput(interval="millis/1000")
            )
        ]

    def _outputs(self):
        return [NodeOutput(name="robot-status", data_type=DataType.ARRAY)]


def main():
    node = RuntimeNode(ROSServerNode)
    executor = NodeExecutor(node)

    ros_manager = ROSManager()
    ros_manager.initialize_and_spin()

    tick_counter = 0

    @executor.register_callback(input_ids="tick")
    async def handle_tick(event: InputMessage) -> None:
        nonlocal tick_counter
        tick_counter += 1

        # Perform health check every 100 ticks
        if tick_counter % 100 == 0:
            health_status = ros_manager.health_check()
            print(f"ROSManager : {health_status}")

        # Send ROS messages
        if msgs := [msg for _, msg in ros_manager.get_ros_messages()]:
            node.send(port="robot-status", data=msgs)

    ros_action = ros_manager.get_available_actions()
    ros_service = ros_manager.get_available_services()
    skill_classes = SkillMeta.get_skills_by_type("robot")

    for skill_name, skill_class in skill_classes.items():
        method_name = SkillProxy.rpc_name_to_method_name(skill_name)
        if method_name in ros_action or method_name in ros_service:
            # Capture loop variables in closure by creating a factory function
            def create_handler(skill_class):
                async def handler(msg: ActionMessage) -> tuple[pa.Array, DataType]:
                    payload: bytes = msg.decode_payload().tobytes()

                    if payload:
                        payload_dict = json.loads(payload)
                    else:
                        payload_dict = {}

                    try:
                        request = skill_class.Request(**payload_dict)
                        resp, _ = await skill_class.execute(request)
                        response = resp.model_dump_json().encode("utf-8")
                    except Exception as e:
                        response = json.dumps({"error": str(e)}).encode("utf-8")

                    return pa.array(
                        np.frombuffer(response, dtype=np.uint8)
                    ), DataType.ARRAY

                return handler

            node.action_method(create_handler(skill_class), method_name=skill_name)
            print(f"ros node registered {skill_name}")

    executor.start()
    ros_manager.shutdown()


if __name__ == "__main__":
    main()
