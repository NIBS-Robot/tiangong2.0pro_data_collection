cmake_minimum_required(VERSION 3.8)
project(astrabot_controller_interface)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

find_package(nav_msgs REQUIRED)

find_package(rosidl_default_generators REQUIRED)
find_package(visualization_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  action/MPCControlCommand.action
  action/MotionControl.action
  action/GraspObject.action
  srv/TrajectoryCommand.srv
  srv/GraspObject.srv
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs nav_msgs visualization_msgs
)

ament_package()
