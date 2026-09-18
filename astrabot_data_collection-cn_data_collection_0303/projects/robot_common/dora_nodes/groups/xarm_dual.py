"""Group abstraction for xarm dual robot."""

from robot_runtime.dora import (
    NodeGroupChild,
    GroupInput,
)
from robot_common.robot_setups.xarm.nodes.xarm_dual_control_node import (
    XArmDualControlNodeConfig,
)
from robot_common.dora_nodes.sensors.single_zed_node import SingleZedNode
from robot_common.dora_nodes.sensors.webcam_node import WebCamNode
from dataclasses import dataclass


class XArmDualGroup(NodeGroupChild):
    """XArm dual hardware node group.

    Members:
        - control_left
        - control_right
        - head_camera
        - chest_camera
        - left_wrist_camera
        - right_wrist_camera
    """

    id: str = "xarm_dual"

    def _nodes(self):
        self.control_left = XArmDualControlNodeConfig(
            id="control_left", xarm_ip="192.168.10.241", teleop_mode=True
        )
        self.control_right = XArmDualControlNodeConfig(
            id="control_right", xarm_ip="192.168.10.245", teleop_mode=True
        )
        self.head_cam = SingleZedNode(
            id="head_camera",
            envs={
                "SERIAL_NUMBER": 14342998,  # ZED M
                "IMAGE_WIDTH": 640,
                "IMAGE_HEIGHT": 480,
                "FPS": 30,
                "ZED_RESOLUTION": "HD720",
                "VISUALIZE": 0,
                "ENABLE_DEPTH": 0,
                "VISUALIZE_DEPTH": 0,
                "DEPTH_FILTER": 0,
                "ENABLE_RECORDING_SVO2": 1,
            },
        )
        self.chest_cam = WebCamNode(
            id="chest_cam",
            envs={
                "CAMERA_ID": 8,
                "IMAGE_WIDTH": 640,
                "IMAGE_HEIGHT": 480,
                "FPS": 30,
                "VISUALIZE": 1,
            },
        )
        self.fisheye_cam = WebCamNode(
            id="chest_cam",
            envs={
                "CAMERA_ID": 8,
                "IMAGE_WIDTH": 640,
                "IMAGE_HEIGHT": 480,
                "FPS": 30,
                "VISUALIZE": 1,
            },
        )
        self.left_wrist_camera = WebCamNode(
            id="left_wrist_camera",
            envs={
                "CAMERA_ID": 0,
                "IMAGE_WIDTH": 640,
                "IMAGE_HEIGHT": 480,
                "FPS": 30,
                "VISUALIZE": 1,
            },
        )
        self.right_wrist_camera = WebCamNode(
            id="right_wrist_camera",
            envs={
                "CAMERA_ID": 4,
                "IMAGE_WIDTH": 640,
                "IMAGE_HEIGHT": 480,
                "FPS": 30,
                "VISUALIZE": 1,
            },
        )

        return [
            self.control_left,
            self.control_right,
            self.head_cam,
            self.left_wrist_camera,
            self.right_wrist_camera,
            self.chest_cam,
        ]

    def _inputs(self):
        @dataclass
        class InputPorts:
            stop: GroupInput = GroupInput(
                name="stop", description="stop signal"
            ).with_sink(
                [
                    self.control_left.inputs["stop"],
                    self.control_right.inputs["stop"],
                    self.head_cam.inputs["stop"],
                    self.left_wrist_camera.inputs["stop"],
                    self.right_wrist_camera.inputs["stop"],
                    self.chest_cam.inputs["stop"],
                    self.fisheye_cam.inputs["stop"],
                ]
            )
            reset: GroupInput = GroupInput(
                name="reset", description="reset signal"
            ).with_sink(
                [
                    self.control_left.inputs["reset"],
                    self.control_right.inputs["reset"],
                ]
            )
            action_left: GroupInput = GroupInput(
                name="action_left", description="action signal for left arm"
            ).with_sink(
                self.control_left.inputs["action"],
            )
            action_right: GroupInput = GroupInput(
                name="action_right", description="action signal for right arm"
            ).with_sink(
                self.control_right.inputs["action"],
            )
            episode_status: GroupInput = GroupInput(name="episode_status").with_sink(
                self.head_cam.inputs["episode_status"],
            )

        self.input_ports: InputPorts = InputPorts()
        return list(self.input_ports.__dict__.values())
