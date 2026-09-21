
cmake_minimum_required(VERSION 3.8)
project(bodyctrl_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)


# 生成消息文件
rosidl_generate_interfaces(${PROJECT_NAME}
  msg/MotorStatus.msg
  msg/MotorStatusMsg.msg
  msg/SetMotorPosition.msg
  msg/CmdSetMotorPosition.msg
  # 软急停信号源: /power/board/key_status 的 is_estop / is_remote_estop
  # 天工2.0 Pro 真机硬件接口 (tiangong2pro_hardware) 依赖此消息
  msg/PowerBoardKeyStatus.msg
  # 真机 SDK 自报状态: /bodycontrol_state, 每条指令话题是 IDLE 还是 RUNNING。
  # 排查"指令发出去但机械臂不动"时这是唯一的判据 —— 真机文档没有记录此话题。
  msg/NodeState.msg
  # 力位混合模式 (/arm/cmd_ctrl): 带 kp/kd 的阻抗控制, 文档 4.4.2.2。
  # 与位置模式 (/arm/cmd_pos) 是两种不同的控制模式, 不是它的替代品 ——
  # 位置模式工作正常且是天工2.0 Pro 真机上**唯一**在用的下发通道
  # (tiangong2pro_hardware 只实现了 /arm/cmd_pos), 这两条消息目前无人使用,
  # 注册它们只是为了将来留口子。
  msg/MotorCtrl.msg
  msg/CmdMotorCtrl.msg
  # 速度模式 (/arm/cmd_vel): 文档 4.4.2.3。
  msg/SetMotorSpeed.msg
  msg/CmdSetMotorSpeed.msg
  # 相对位置模式 (/arm/cmd_dis): 文档 4.4.2 未单列, 消息定义在 srv/ 旁边。
  msg/SetMotorDistance.msg
  msg/CmdSetMotorDistance.msg
  DEPENDENCIES std_msgs geometry_msgs
)

# 生成服务文件
# rosidl_generate_interfaces(${PROJECT_NAME}
#   "srv/MotorInit.srv"
#   "srv/MotorStart.srv"
#   "srv/MotorStop.srv"
#   "srv/XSensImuInit.srv"
#   "srv/ResetMotorZeroOffset.srv"
#   "srv/SetMotorZeroOffset.srv"
#   DEPENDENCIES std_msgs geometry_msgs
# )

ament_export_dependencies(rosidl_default_runtime)
ament_package()
