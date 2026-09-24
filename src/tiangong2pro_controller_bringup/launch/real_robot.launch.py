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

★ 硬件接口是**纯转发层**: write() 每周期把 command interface 上的位置原样发到
  /arm/cmd_pos, 不限幅、不限速、不做软启动、不看指令看门狗 —— 那些由上游
  (MPC / 仲裁) 与下游 (厂商驱动器) 各自负责。它只保留两条与"转发"正交的东西:
  软急停闩锁 (~/clear_estop 复位) 与 /arm/status 断流判错。

★ 由此产生一条硬性启动顺序要求: 上游 (MPC/MRT) 必须先就绪并把参考置为当前位姿,
  再激活本硬件接口。本层不做 arming (首条指令不取实测位置), 激活后第一个 write()
  就会按 command interface 上的初值下发 —— 上游没起来时那个初值是控制器初值,
  机械臂会朝它跳。

前置条件: 真机 SDK (body_control) 必须先跑起来。
        硬件接口的 on_activate **不会**因为收不到 /arm/status 就拒绝激活
        (CM 启动时 configure→activate 只隔 ~20 µs, 那样会让真机链路永远起不来);
        它只打一条 WARN。
        若 SDK 压根没跑, read() 会在激活后 status_startup_timeout_ms_ (默认 5 s)
        仍收不到 /arm/status 时报 ERROR, 让 controller_manager 停下。
        更稳妥的做法是照搬 start_tiangong2pro_real.sh 阶段 0 的预检查,
        不要指望 on_activate 拦截。

用法:
    ros2 launch tiangong2pro_controller_bringup real_robot.launch.py
    ros2 launch tiangong2pro_controller_bringup real_robot.launch.py --show-args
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

    # body_yaw_joint 在真机上不由我们控制 (腰部归厂商 body_control 管, 硬件接口
    # 只注册了 14 个臂关节), 所以 /joint_states 里没有它 -> robot_state_publisher
    # 不会发布 pelvis -> waist_yaw_link 这段变换 -> pelvis 以下的整条 TF 链断开,
    # 两条臂的 TCP 全都取不到。仿真里没这问题, 因为仿真的硬件接口把腰也注册了。
    #
    # 这里把它改成 fixed: 固定关节走 /tf_static, 不看 /joint_states, 于是这条
    # 变换无条件发出来, TF 链重新连通。改成固定暗含"腰在零位"—— 这跟 MPC 模型
    # 的假设本来就一致 (task.info 里 body_yaw 被固定在 0), 所以是真机上前提条件
    # 的一部分: 上电后必须先把腰摆到零位。URDF 里没有别的办法做这件事:
    # 源描述 tiangong2.0_pro_urdf.urdf 是共享的, 直接改会连带破坏 Gazebo
    # (仿真的 gazebo_control.xacro 把 body_yaw 注册成了受控关节)。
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
