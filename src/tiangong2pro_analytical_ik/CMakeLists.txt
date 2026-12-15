cmake_minimum_required(VERSION 3.16)
project(tiangong2pro_analytical_ik)
find_package(ament_cmake REQUIRED)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

add_library(arm_ik src/arm_ik.cpp)
target_compile_features(arm_ik PUBLIC cxx_std_17)
target_link_libraries(arm_ik PUBLIC Eigen3::Eigen)
target_include_directories(arm_ik PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
install(TARGETS arm_ik EXPORT export_arm_ik ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_arm_ik HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3)

include(CTest)
if(BUILD_TESTING)
  find_package(tiangong2pro_urdf REQUIRED)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(pinocchio REQUIRED IMPORTED_TARGET pinocchio)
  add_executable(arm_ik_test test/arm_ik_test.cpp)
  target_link_libraries(arm_ik_test PRIVATE arm_ik PkgConfig::pinocchio)
  add_test(NAME arm_ik_test COMMAND arm_ik_test
    "${tiangong2pro_urdf_DIR}/../urdf/tiangong2.0_pro_urdf.urdf")
endif()
ament_package()
