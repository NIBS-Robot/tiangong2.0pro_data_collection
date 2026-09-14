#!/usr/bin/env python3
"""
Gazebo 仿真启动文件
启动 Gazebo + 加载 Astrabot XR1 机器人 + ros2_control 控制器
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    # ================================================================
    # 包路径
    # ================================================================
    pkg_share = get_package_share_directory("astrabot_xr1_evt2_description")
    gazebo_ros_pkg_share = get_package_share_directory("gazebo_ros")

    # ================================================================
    # Launch 参数
    # ================================================================
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    world_file = LaunchConfiguration(
        "world_file",
        default=os.path.join(pkg_share, "worlds", "empty.world"),
    )
    xacro_file = LaunchConfiguration(
        "xacro_file",
        default=os.path.join(pkg_share, "urdf", "astrabot_gazebo_xr1_evt2.urdf.xacro"),
    )

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock",
    )
    declare_world_file = DeclareLaunchArgument(
        "world_file",
        default_value=world_file,
        description="Gazebo world file path",
    )
    declare_xacro_file = DeclareLaunchArgument(
        "xacro_file",
        default_value=xacro_file,
        description="xacro file for the robot",
    )

    # ================================================================
    # 用 OpaqueFunction 处理 URDF：xacro 展开 + package://→file:// 替换
    # ================================================================
    def get_urdf_content():
        import subprocess
        xacro_path = os.path.join(pkg_share, "urdf", "astrabot_gazebo_xr1_evt2.urdf.xacro")
        result = subprocess.run(
            ["xacro", xacro_path],
            capture_output=True, text=True, check=True,
        )
        urdf = result.stdout
        urdf = urdf.replace(
            "package://astrabot_xr1_evt2_description/",
            f"file://{pkg_share}/",
        )
        return urdf

    robot_description = {"robot_description": get_urdf_content()}

    # ================================================================
    # 启动 Gazebo 仿真
    # ================================================================
    start_gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_pkg_share, "launch", "gazebo.launch.py")
        ),
        launch_arguments={
            "world": world_file,
            "pause": "false",
        }.items(),
    )

    # ================================================================
    # 在 Gazebo 中生成机器人
    # ================================================================
    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=[
            "-topic", "robot_description",
            "-entity", "astrabot_xr1",
            "-x", "0.0",
            "-y", "0.0",
            "-z", "0.08",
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
    # Gazebo 的 gazebo_ros2_control 插件会自动启动内部 controller_manager，
    # 无需单独的 ros2_control_node。控制器配置通过 URDF 中的 <gazebo> 标签传入。
    # ================================================================

    # ================================================================
    # 延迟加载控制器 (等 Gazebo 启动后，spawner 与 Gazebo 内部 /controller_manager 通信)
    # ================================================================
    def make_spawner(name):
        return Node(
            package="controller_manager",
            executable="spawner",
            arguments=[name, "-c", "/controller_manager"],
            output="screen",
        )

    # 延迟 3 秒后加载控制器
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

    left_gripper_controller_spawner = TimerAction(
        period=5.0,
        actions=[make_spawner("left_gripper_controller")],
    )

    right_gripper_controller_spawner = TimerAction(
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
            declare_xacro_file,
            start_gazebo,
            robot_state_publisher,
            spawn_robot,
            joint_state_broadcaster_spawner,
            arm_forward_spawner,
            neck_forward_spawner,
            left_gripper_controller_spawner,
            right_gripper_controller_spawner,
        ]
    )
