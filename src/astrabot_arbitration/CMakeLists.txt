cmake_minimum_required(VERSION 3.8)
project(astrabot_arbitration)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()


# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(astrabot_controller_interface REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(diagnostic_updater REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(realtime_tools REQUIRED)

find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

set(dependencies
  rclcpp
  ament_index_cpp
  rclcpp_lifecycle
  std_msgs
  astrabot_controller_interface
  diagnostic_updater
  realtime_tools
)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)


rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RobotCtrlCmd.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime std_msgs geometry_msgs nav_msgs)


include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
)

add_executable(astrabot_arbitration_node
  src/astrabot_arbitration_node.cpp
  src/astrabot_arbitration.cpp
)
ament_target_dependencies(astrabot_arbitration_node
  ${dependencies}
)

rosidl_target_interfaces(astrabot_arbitration_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

target_include_directories(astrabot_arbitration_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
)
target_compile_options(astrabot_arbitration_node PUBLIC ${FLAGS})


install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(
  TARGETS 
  astrabot_arbitration_node 
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
