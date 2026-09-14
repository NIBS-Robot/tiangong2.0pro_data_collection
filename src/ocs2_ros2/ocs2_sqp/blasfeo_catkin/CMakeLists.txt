cmake_minimum_required(VERSION 3.14)
project(blasfeo_catkin)

find_package(ament_cmake REQUIRED)

include(FetchContent)

# Define directories
set(BLASFEO_INSTALL_PREFIX ${CMAKE_INSTALL_PREFIX} CACHE STRING "Blasfeo install path")
set(BLASFEO_INCLUDE_DIR ${BLASFEO_INSTALL_PREFIX}/include)
set(BLASFEO_LIB_DIR ${BLASFEO_INSTALL_PREFIX}/lib)
set(BLASFEO_DOWNLOAD_DIR ${CMAKE_CURRENT_BINARY_DIR}/download)
set(BLASFEO_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/build)

# Create directories if they do not exist
file(MAKE_DIRECTORY ${BLASFEO_INCLUDE_DIR})
file(MAKE_DIRECTORY ${BLASFEO_LIB_DIR})
file(MAKE_DIRECTORY ${BLASFEO_DOWNLOAD_DIR})
file(MAKE_DIRECTORY ${BLASFEO_BUILD_DIR})

# BLASFEO Settings
set(BUILD_SHARED_LIBS ON CACHE STRING "Build shared libraries" FORCE)
set(TARGET GENERIC CACHE STRING "Target architecture" FORCE)
set(BLASFEO_EXAMPLES OFF CACHE BOOL "Examples enabled")

########################################
# Use local blasfeo source instead of downloading
########################################

set(BLASFEO_LOCAL_SOURCE_DIR
    ${CMAKE_CURRENT_SOURCE_DIR}/blasfeo
    CACHE PATH "Pre-downloaded blasfeo source path"
)

if (NOT EXISTS ${BLASFEO_LOCAL_SOURCE_DIR})
    message(FATAL_ERROR
        "blasfeo source not found at ${BLASFEO_LOCAL_SOURCE_DIR}\n"
        "Please clone it manually:\n"
        "git clone git@gitlab.astrabot.com:xlab/third_party/blasfeo.git ${BLASFEO_LOCAL_SOURCE_DIR}"
    )
endif()

# mimic FetchContent layout so rest of your script stays unchanged
set(BLASFEO_DOWNLOAD_DIR ${BLASFEO_LOCAL_SOURCE_DIR})

add_subdirectory(
    ${BLASFEO_DOWNLOAD_DIR}
    ${BLASFEO_BUILD_DIR}
)

message(STATUS "Using LOCAL blasfeo source: ${BLASFEO_DOWNLOAD_DIR}")

# Copy header to where ament_cmake expects them
file(GLOB_RECURSE HEADERS "${BLASFEO_DOWNLOAD_DIR}/include/*.h")
foreach(HEADER_FILE ${HEADERS})
	message(STATUS "FOUND HEADER: " ${HEADER_FILE})
	file(COPY ${HEADER_FILE} DESTINATION ${BLASFEO_INCLUDE_DIR})
endforeach()

# Install the library where ament_cmake expects them
set_target_properties(blasfeo PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${BLASFEO_LIB_DIR})

# Propagate dependencies
ament_export_include_directories(include)
ament_export_dependencies(
	blasfeo
)

ament_package(CONFIG_EXTRAS "cmake/blasfeo-extras.cmake.in")
