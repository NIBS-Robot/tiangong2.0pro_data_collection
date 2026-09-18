#!/usr/bin/env python3
"""
Ignition Gazebo 仿真启动文件 (天工2.0 Pro)
启动 gz sim + 加载机器人 + ros2_control 控制器

与 astrabot_xr1_evt2_description/launch/gz_sim.launch.py 的差异:
- xacro / package 前缀 / spawn 名换成 tiangong2pro
- spawn 高度默认 0.95 (腿链长 0.833 + 脚底厚度, 可用 spawn_z 调整)
- headless 开关: true 时 gz 只起服务器 (-s), 用于无显示器容器
- 无摄像头 image_bridge (重放验证不需要)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    # ================================================================
    # 包路径
    # ================================================================
    pkg_share = get_package_share_directory("tiangong2pro_urdf")

    # ================================================================
    # Launch 参数
    # ================================================================
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    headless = LaunchConfiguration("headless", default="false")
    spawn_z = LaunchConfiguration("spawn_z", default="0.95")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock",
    )
    declare_headless = DeclareLaunchArgument(
        "headless",
        default_value="false",
        description="Run gz server only (no GUI client)",
    )
    declare_spawn_z = DeclareLaunchArgument(
        "spawn_z",
        default_value="0.95",
        description="Spawn height of pelvis above ground",
    )
    declare_world_file = DeclareLaunchArgument(
        "world_file",
        default_value=os.path.join(pkg_share, "worlds", "empty.world"),
        description="Gazebo world file path",
    )

    # ================================================================
    # 处理 URDF：xacro 展开 + package://→file:// 替换
    # ================================================================
    def get_urdf_content():
        import subprocess

        xacro_path = os.path.join(pkg_share, "urdf", "tiangong2pro_gazebo.urdf.xacro")
        result = subprocess.run(
            ["xacro", xacro_path], capture_output=True, text=True, check=True
        )
        urdf = result.stdout
        urdf = urdf.replace(
            "package://tiangong2pro_urdf/",
            f"file://{pkg_share}/",
        )
        return urdf

    robot_description = {"robot_description": get_urdf_content()}

    # ================================================================
    # OpaqueFunction：动态解析 world_file / headless 并启动 gz sim
    # ================================================================
    def launch_gz_sim(context):
        import os as _os
        world_file_val = LaunchConfiguration("world_file").perform(context)
        headless_val = LaunchConfiguration("headless").perform(context).lower()
        gz_args = f"-r {world_file_val}"
        if headless_val in ("true", "1", "yes"):
            # -s: 只运行 gz sim 服务器 (无 GUI)
            gz_args += " -s"

        # 确保 DISPLAY 环境变量正确设置 (headless 下仅为兼容)
        _os.environ.setdefault("DISPLAY", ":1")

        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    _os.path.join(
                        get_package_share_directory("ros_gz_sim"),
                        "launch",
                        "gz_sim.launch.py",
                    )
                ),
                launch_arguments={
                    "gz_args": gz_args,
                }.items(),
            )
        ]

    start_gz_sim = OpaqueFunction(function=launch_gz_sim)

    # ================================================================
    # 在 Gazebo 中生成机器人（使用 ros_gz_sim create）
    # ================================================================
    def make_spawn_robot(context):
        spawn_z_val = LaunchConfiguration("spawn_z").perform(context)
        return [
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-topic",
                    "robot_description",
                    "-name",
                    "tiangong2pro",
                    "-x",
                    "0.0",
                    "-y",
                    "0.0",
                    "-z",
                    spawn_z_val,
                ],
                output="screen",
            )
        ]

    spawn_robot = OpaqueFunction(function=make_spawn_robot)

    # ================================================================
    # robot_state_publisher — 发布 TF
    # ================================================================
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="both",
        parameters=[
            {"use_sim_time": use_sim_time},
            robot_description,
        ],
    )

    # ================================================================
    # ros_gz_bridge — 桥接 /clock 从 gz 到 ROS
    # ================================================================
    bridge_clock = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
        output="screen",
    )

    # ================================================================
    # 延迟加载控制器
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

    # ================================================================
    # 组装 LaunchDescription
    # ================================================================
    return LaunchDescription(
        [
            declare_use_sim_time,
            declare_headless,
            declare_spawn_z,
            declare_world_file,
            start_gz_sim,
            robot_state_publisher,
            spawn_robot,
            bridge_clock,
            joint_state_broadcaster_spawner,
            arm_forward_spawner,
        ]
    )
