cmake_minimum_required(VERSION 3.5)
set(CMAKE_CXX_STANDARD 17)
project(tiangong2pro_controller_bringup)

set(dependencies
  rclcpp
  tf2_ros
  tf2_geometry_msgs
  urdf
  kdl_parser
  robot_state_publisher
  visualization_msgs
  geometry_msgs
  nav_msgs
  rclcpp_action
  control_msgs
  trajectory_msgs
  interactive_markers
  vision_msgs
  example_interfaces
  realtime_tools
  astrabot_controller_interface
  diagnostic_updater
  diagnostic_msgs

  ocs2_ros_interfaces
  ocs2_core
  ocs2_ddp
  ocs2_mpc
  ocs2_robotic_tools
  ocs2_pinocchio_interface
  ocs2_self_collision
  ocs2_self_collision_visualization
  tiangong2pro_controller
  Boost
  pinocchio
  hpp-fcl
  ocs2_sqp
  ocs2_slp
  
)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(urdf REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(robot_state_publisher REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(interactive_markers REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(example_interfaces REQUIRED)
find_package(astrabot_controller_interface REQUIRED)
find_package(diagnostic_updater REQUIRED)
find_package(diagnostic_msgs REQUIRED)

find_package(ocs2_ros_interfaces REQUIRED)
find_package(ocs2_core REQUIRED)
find_package(ocs2_ddp REQUIRED)
find_package(ocs2_mpc REQUIRED)
find_package(ocs2_robotic_tools REQUIRED)
find_package(ocs2_pinocchio_interface REQUIRED)
find_package(ocs2_self_collision REQUIRED)
find_package(ocs2_self_collision_visualization REQUIRED)
find_package(ocs2_sqp REQUIRED)
find_package(ocs2_slp REQUIRED)
find_package(tiangong2pro_controller REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(hpp-fcl REQUIRED)

find_package(Boost REQUIRED COMPONENTS
  system
  filesystem
  log_setup
  log
)

find_package(PkgConfig REQUIRED)
pkg_check_modules(pinocchio REQUIRED pinocchio)
pkg_check_modules(coal REQUIRED coal)

# pkg_check_modules() only yields -l names, and dependencies such as
# tiangong2pro_controller export plain, directory-less names (e.g. "coal") in
# their INTERFACE_LINK_LIBRARIES. Put the matching -L directories on the link
# line so those names resolve.
link_directories(
  ${pinocchio_LIBRARY_DIRS}
  ${coal_LIBRARY_DIRS}
)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

###########
## Build ##
###########

set(FLAGS
  ${OCS2_CXX_FLAGS}
  ${pinocchio_CFLAGS_OTHER}
  -Wno-ignored-attributes
  -Wno-invalid-partial-specialization   # to silence warning with unsupported Eigen Tensor
  -DPINOCCHIO_URDFDOM_TYPEDEF_SHARED_PTR
  -DPINOCCHIO_URDFDOM_USE_STD_SHARED_PTR
)

include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${pinocchio_INCLUDE_DIRS}
  ${hpp-fcl_INCLUDE_DIRS}
)

# MPC node
add_executable(tiangong2pro_mpc_node
  src/tiangong2pro_mpc_node.cpp
  src/task/TaskReceiver.cpp
)
ament_target_dependencies(tiangong2pro_mpc_node
  ${dependencies}
)
target_compile_options(tiangong2pro_mpc_node PUBLIC ${FLAGS})


# Dummy node
add_executable(tiangong2pro_mrt_node
  src/tiangong2pro_mrt_node.cpp
  src/control/tiangong2pro_motion_monitor.cpp
  src/control/tiangong2pro_controller.cpp
  src/control/tiangong2pro_robot_state.cpp
  src/control/tiangong2pro_mrt_loop.cpp
  src/command/TargetTrajectoriesRosRTPublisher.cpp
)
ament_target_dependencies(tiangong2pro_mrt_node
  ${dependencies}
)
target_compile_options(tiangong2pro_mrt_node PUBLIC ${FLAGS})

# Target node
add_executable(tiangong2pro_marker_node
  src/tiangong2pro_marker_node.cpp
  src/control/tiangong2pro_interactive.cpp
)
ament_target_dependencies(tiangong2pro_marker_node
  ${dependencies}
)
target_compile_options(tiangong2pro_marker_node PUBLIC ${FLAGS})


# Task Command node
add_executable(tiangong2pro_task_command_node
  src/tiangong2pro_task_command_node.cpp
  src/task/TaskKeyboardPublisher.cpp
)
ament_target_dependencies(tiangong2pro_task_command_node
  ${dependencies}
)
target_compile_options(tiangong2pro_task_command_node PUBLIC ${FLAGS})

# Move Server node
add_executable(tiangong2pro_move_server_node
  src/tiangong2pro_move_server_node.cpp
  src/tiangong2pro_move_server.cpp
)
target_include_directories(tiangong2pro_move_server_node
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(tiangong2pro_move_server_node
  ${dependencies}
  "rclcpp_action"
  "std_msgs"
  "geometry_msgs"
  "tf2"
  "tf2_ros"
  "tf2_geometry_msgs"
)
target_compile_options(tiangong2pro_move_server_node PUBLIC ${FLAGS})

####################
## Clang tooling ###
####################

find_package(cmake_clang_tools QUIET)
if (cmake_clang_tools_FOUND)
  message(STATUS "Run clang tooling")
  add_clang_tooling(
    TARGETS tiangong2pro_mpc_node tiangong2pro_mrt_node
    SOURCE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    CT_HEADER_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
    CF_WERROR
  )
endif (cmake_clang_tools_FOUND)

#############
## Install ##
#############

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(
  TARGETS 
    tiangong2pro_mpc_node 
    tiangong2pro_mrt_node 
    tiangong2pro_marker_node
    tiangong2pro_task_command_node
    tiangong2pro_move_server_node
    DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(DIRECTORY launch rviz
  DESTINATION share/${PROJECT_NAME}/
)
install(DIRECTORY scripts DESTINATION share/${PROJECT_NAME})

ament_export_dependencies(${dependencies})  
ament_export_include_directories("include/${PROJECT_NAME}")
ament_package()
