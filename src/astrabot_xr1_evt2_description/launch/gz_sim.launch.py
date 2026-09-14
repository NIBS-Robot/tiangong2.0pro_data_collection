#!/usr/bin/env python3
"""
Ignition Gazebo 仿真启动文件（从 Classic Gazebo 迁移而来）
启动 gz sim + 加载 Astrabot XR1 机器人 + ros2_control 控制器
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
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    # ================================================================
    # 包路径
    # ================================================================
    pkg_share = get_package_share_directory("astrabot_xr1_evt2_description")

    # ================================================================
    # Launch 参数
    # ================================================================
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock",
    )
    declare_world_file = DeclareLaunchArgument(
        "world_file",
        default_value=os.path.join(pkg_share, "worlds", "table.world"),
        description="Gazebo world file path",
    )

    # ================================================================
    # 处理 URDF：xacro 展开 + package://→file:// 替换
    # ================================================================
    def get_urdf_content():
        import subprocess

        xacro_path = os.path.join(
            pkg_share, "urdf", "astrabot_gazebo_xr1_evt2.urdf.xacro"
        )
        result = subprocess.run(
            ["xacro", xacro_path], capture_output=True, text=True, check=True
        )
        urdf = result.stdout
        urdf = urdf.replace(
            "package://astrabot_xr1_evt2_description/",
            f"file://{pkg_share}/",
        )
        return urdf

    robot_description = {"robot_description": get_urdf_content()}

    # ================================================================
    # OpaqueFunction：动态解析 world_file 并启动 gz sim
    # ================================================================
    def launch_gz_sim(context):
        import os as _os
        world_file_val = LaunchConfiguration("world_file").perform(context)
        gz_args = f"-r {world_file_val}"

        # 确保 DISPLAY 环境变量正确设置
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
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic",
            "robot_description",
            "-name",
            "astrabot_xr1",
            "-x",
            "0.0",
            "-y",
            "0.0",
            "-z",
            "0.08",
        ],
        output="screen",
    )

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
    # ros_gz_bridge — 桥接 Ignition 和 ROS 2 的话题
    #   将 /clock 从 gz 桥接到 ROS
    # ================================================================
    bridge_clock = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
        output="screen",
    )

    # ================================================================
    # 摄像头桥接 — 将 Ignition 摄像头图像桥接到 ROS topic
    # ================================================================
    bridge_zed_camera = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/zed_camera/image_raw"],
        output="screen",
    )
    bridge_left_arm_camera = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/left_arm_camera/image_raw"],
        output="screen",
    )
    bridge_right_arm_camera = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/right_arm_camera/image_raw"],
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
        actions=[make_spawner("astrabot_arm_forward_position_controller")],
    )
    neck_forward_spawner = TimerAction(
        period=5.0,
        actions=[make_spawner("astrabot_neck_forward_controller")],
    )
    left_gripper_spawner = TimerAction(
        period=5.0,
        actions=[make_spawner("left_gripper_controller")],
    )
    right_gripper_spawner = TimerAction(
        period=5.0,
        actions=[make_spawner("right_gripper_controller")],
    )

    # ================================================================
    # 组装 LaunchDescription
    # ================================================================
    return LaunchDescription(
        [
            declare_use_sim_time,
            declare_world_file,
            start_gz_sim,
            robot_state_publisher,
            spawn_robot,
            bridge_clock,
            bridge_zed_camera,
            bridge_left_arm_camera,
            bridge_right_arm_camera,
            joint_state_broadcaster_spawner,
            arm_forward_spawner,
            neck_forward_spawner,
            left_gripper_spawner,
            right_gripper_spawner,
        ]
    )
