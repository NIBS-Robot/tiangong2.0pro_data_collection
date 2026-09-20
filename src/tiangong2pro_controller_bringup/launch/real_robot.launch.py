#!/usr/bin/env python3
"""
天工2.0 Pro 真机 bringup (不含 MPC/MRT)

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

控制器名 / 关节顺序 / 接口名与仿真逐字节一致 —— 这是仿真->真机能"丝滑"
迁移的关键。MPC 侧 task.info 里硬编码的 controller_name 一个字都不用改。

前置条件: 真机 SDK (body_control) 必须先跑起来。
        硬件接口的 on_activate 会检查 /arm/status, 收不到就拒绝激活并让
        本节点直接报错退出 —— 这是故意的, 免得在不知道机械臂当前位置的
        情况下发出第一条指令。

用法:
    ros2 launch tiangong2pro_controller_bringup real_robot.launch.py
    ros2 launch tiangong2pro_controller_bringup real_robot.launch.py --show-args
"""

import os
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
    def get_urdf_content(context):
        xacro_path = LaunchConfiguration("xacro_file").perform(context)
        result = subprocess.run(
            ["xacro", xacro_path], capture_output=True, text=True, check=True
        )
        urdf = result.stdout
        urdf = urdf.replace("package://tiangong2pro_urdf/", f"file://{pkg_share}/")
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
                # 硬件接口的日志 (关节表 / 参数 / 安全门) 走 stderr, 都留着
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
