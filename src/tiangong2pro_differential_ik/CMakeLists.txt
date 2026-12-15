cmake_minimum_required(VERSION 3.16)
project(tiangong2pro_differential_ik)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(tiangong2pro_analytical_ik REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(interactive_markers REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(pinocchio REQUIRED IMPORTED_TARGET pinocchio)

add_executable(tiangong2pro_differential_ik_node
  src/tiangong2pro_differential_ik_node.cpp
)
target_include_directories(tiangong2pro_differential_ik_node
  PRIVATE
    include
    ${Boost_INCLUDE_DIRS}
)
target_link_libraries(tiangong2pro_differential_ik_node
  Eigen3::Eigen
  PkgConfig::pinocchio
  tiangong2pro_analytical_ik::arm_ik
)
ament_target_dependencies(tiangong2pro_differential_ik_node
  rclcpp
  sensor_msgs
  std_msgs
)
target_compile_options(tiangong2pro_differential_ik_node
  PRIVATE
    ${pinocchio_CFLAGS_OTHER}
    -DPINOCCHIO_URDFDOM_TYPEDEF_SHARED_PTR
    -DPINOCCHIO_URDFDOM_USE_STD_SHARED_PTR
)

add_executable(tiangong2pro_rviz_playground_node
  src/tiangong2pro_rviz_playground_node.cpp
)
target_include_directories(tiangong2pro_rviz_playground_node PRIVATE include)
ament_target_dependencies(tiangong2pro_rviz_playground_node
  rclcpp
  sensor_msgs
  std_msgs
  geometry_msgs
  visualization_msgs
  interactive_markers
)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME analytical_tracking COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test/analytical_tracking_test.py
    $<TARGET_FILE:tiangong2pro_differential_ik_node>)
  add_test(NAME lqr_arm_frame COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test/analytical_tracking_test.py
    $<TARGET_FILE:tiangong2pro_differential_ik_node> lqr)
  set_tests_properties(analytical_tracking lqr_arm_frame PROPERTIES TIMEOUT 20)
  add_executable(differential_ik_lqr_self_test
    test/differential_ik_lqr_self_test.cpp
  )
  target_include_directories(differential_ik_lqr_self_test PRIVATE include)
  target_link_libraries(differential_ik_lqr_self_test PRIVATE Eigen3::Eigen)
  add_test(NAME differential_ik_lqr_self_test COMMAND differential_ik_lqr_self_test)
endif()

install(
  TARGETS
    tiangong2pro_differential_ik_node
    tiangong2pro_rviz_playground_node
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch rviz DESTINATION share/${PROJECT_NAME})

ament_package()
