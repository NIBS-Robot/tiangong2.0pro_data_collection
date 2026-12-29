#!/usr/bin/env python3
"""
天工2.0 Pro 真机 bringup (不含控制算法)

与 tiangong2pro_urdf/launch/gz_sim.launch.py 一一对应, 替代它做那些
Gazebo 不在了就没人做的事:

    gz_sim.launch.py                    real_robot.launch.py
    ------------------------------      ----------------------------------
    gz sim (内含 gz_ros2_control 插件)  →  controller_manager/ros2_control_node
    <plugin>gz_ros2_control/...              <plugin>tiangong2pro_hardware/...
    ros_gz_sim create (spawn 机器人)    →  (真机不需要)
    bridge /clock                       →  (真机用系统时钟)
    robot_state_publisher               →  robot_state_publisher
    spawner x2                          →  spawner x2 (同名同参数)

先启动厂商 body_control。控制器激活且反馈与指令均有效后，硬件插件自动输出。

用法:
    ros2 launch tiangong2pro_urdf real_robot.launch.py
    ros2 launch tiangong2pro_urdf real_robot.launch.py --show-args
"""

import os
import re
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    pkg_share = get_package_share_directory("tiangong2pro_urdf")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="真机必须用系统时钟 (Gazebo 的 /clock 不存在)",
    )
    declare_params_file = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(pkg_share, "config", "real_controllers.yaml"),
        description="controller_manager 参数文件 (控制器定义)",
    )
    declare_xacro_file = DeclareLaunchArgument(
        "xacro_file",
        default_value=os.path.join(pkg_share, "urdf", "tiangong2pro_real.urdf.xacro"),
        description="真机 xacro (含 tiangong2pro_hardware ros2_control 块)",
    )

    use_sim_time = LaunchConfiguration("use_sim_time")

    # ================================================================
    # 展开 xacro -> robot_description
    # ================================================================

    # 硬件只发布 14 个臂关节。保留静态零腰角用于全身模型显示，
    # 这段 TF 不代表实测腰角。双臂控制和采集从 waist_yaw_link 起算。
    _BODY_YAW_FIXED = (
        '<joint name="body_yaw_joint" type="fixed">\n'
        '    <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        '    <parent link="pelvis"/>\n'
        '    <child link="waist_yaw_link"/>\n'
        '  </joint>'
    )

    def get_urdf_content(context):
        xacro_path = LaunchConfiguration("xacro_file").perform(context)
        result = subprocess.run(
            ["xacro", xacro_path], capture_output=True, text=True, check=True
        )
        urdf = result.stdout
        urdf = urdf.replace("package://tiangong2pro_urdf/", f"file://{pkg_share}/")

        urdf, n = re.subn(
            r'<joint name="body_yaw_joint" type="revolute">.*?</joint>',
            _BODY_YAW_FIXED,
            urdf,
            count=1,
            flags=re.S,
        )
        # 静默失败最糟: URDF 照常生成, 但 TF 链还是断的, 现象和没改一模一样。
        # 抓不到就直接抛, 让 launch 当场报错。
        if n != 1:
            raise RuntimeError(
                "在 URDF 里找不到 body_yaw_joint (revolute), TF 断链的修复没生效。"
                "检查 xacro 是否换成了别的机器人描述。"
            )
        return urdf

    def make_control_node(context):
        robot_description = {"robot_description": get_urdf_content(context)}
        params_file = LaunchConfiguration("params_file").perform(context)
        return [
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                name="controller_manager",
                output="both",
                parameters=[robot_description, params_file],
                # 硬件接口的日志 (关节表 / 参数 / 急停 / 断流) 走 stderr, 都留着
                emulate_tty=True,
            )
        ]

    control_node = OpaqueFunction(function=make_control_node)

    # ================================================================
    # robot_state_publisher — 发布 TF (与仿真一致)
    # ================================================================
    def make_rsp(context):
        robot_description = {"robot_description": get_urdf_content(context)}
        return [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="both",
                parameters=[{"use_sim_time": use_sim_time}, robot_description],
            )
        ]

    robot_state_publisher = OpaqueFunction(function=make_rsp)

    # ================================================================
    # 延迟加载控制器 (与 gz_sim.launch.py 的节奏一致)
    # ================================================================
    def make_spawner(name):
        return Node(
            package="controller_manager",
            executable="spawner",
            arguments=[name, "-c", "/controller_manager"],
            output="screen",
        )

    joint_state_broadcaster_spawner = TimerAction(
        period=3.0,
        actions=[make_spawner("joint_state_broadcaster")],
    )
    arm_forward_spawner = TimerAction(
        period=5.0,
        actions=[make_spawner("tiangong2pro_arm_forward_position_controller")],
    )

    return LaunchDescription(
        [
            declare_use_sim_time,
            declare_params_file,
            declare_xacro_file,
            control_node,
            robot_state_publisher,
            joint_state_broadcaster_spawner,
            arm_forward_spawner,
        ]
    )


if __name__ == "__main__":
    generate_launch_description()
