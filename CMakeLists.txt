cmake_minimum_required(VERSION 3.18)
project(coast_voxelmap_cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Same as COAST's MIN_SNAP_EIGEN_SAFETY (ON in the roscopter build), so the baseline is timed
# with the flags it actually flies with. Applied to every C++ file, so all of them agree on
# what eigen_assert means.
option(COAST_EIGEN_SAFETY "Turn Eigen bounds assertions into exceptions, as COAST does" ON)
if(COAST_EIGEN_SAFETY)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/coast_cpu/include/eigen_safety.hpp>")
endif()

# ------------------------------------------------------------------------------------------
# CPU baseline: COAST's SparseVoxelGrid, copied unmodified from byu-magicc/coast.
# ------------------------------------------------------------------------------------------
add_library(coast_voxelmap_cpu STATIC coast_cpu/src/voxel_grid.cpp)
target_include_directories(coast_voxelmap_cpu PUBLIC coast_cpu/include)
target_link_libraries(coast_voxelmap_cpu PUBLIC Eigen3::Eigen)

# Shared by the live node and the replay benchmark: grid setup, scan files, statistics.
add_library(voxelmap_common STATIC common/scan_io.cpp)
target_include_directories(voxelmap_common PUBLIC common)
target_link_libraries(voxelmap_common PUBLIC coast_voxelmap_cpu)

# ------------------------------------------------------------------------------------------
# Replay benchmark (no ROS needed).
# ------------------------------------------------------------------------------------------
add_executable(bench_cpu bench/bench_cpu.cpp)
target_link_libraries(bench_cpu PRIVATE voxelmap_common)

# ------------------------------------------------------------------------------------------
# Live node: Livox PointCloud2 -> voxel map. Built when ROS 2 is sourced.
# ------------------------------------------------------------------------------------------
find_package(rclcpp QUIET)
find_package(sensor_msgs QUIET)
if(rclcpp_FOUND AND sensor_msgs_FOUND)
  add_executable(voxelmap_live live/voxelmap_live.cpp)
  target_link_libraries(voxelmap_live PRIVATE voxelmap_common rclcpp::rclcpp
                        ${sensor_msgs_TARGETS})
else()
  message(STATUS "ROS 2 not found: skipping voxelmap_live "
                 "(source /opt/ros/jazzy/setup.bash and re-run CMake).")
endif()

# ------------------------------------------------------------------------------------------
# Tests (COAST's voxel-map tests)
# ------------------------------------------------------------------------------------------
option(BUILD_TESTING "Build the GoogleTest suite" ON)
find_package(GTest QUIET)
if(BUILD_TESTING AND GTest_FOUND)
  enable_testing()
  add_executable(test_voxelmap tests/test_voxel_grid.cpp tests/test_occupancy_thickness.cpp)
  target_link_libraries(test_voxelmap PRIVATE coast_voxelmap_cpu GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_voxelmap)
endif()
