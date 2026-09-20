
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
