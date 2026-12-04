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
# libhtk (ECEN 528 course library: htkTime_start / htkTime_stop, htkLog, ...). Optional.
# Not part of this repository: point HTK_DIR at a local copy of the course's libhtk.
# Link a target with `target_link_libraries(<target> PRIVATE htk)`; it then sees
# COAST_HAVE_HTK=1 and can `#include "htk.h"`. Call htk_init(&argc, &argv) before timing.
# ------------------------------------------------------------------------------------------
option(COAST_USE_HTK "Build the course's libhtk and make the 'htk' target available" OFF)
set(HTK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/hpc-labs/libhtk" CACHE PATH "libhtk source directory")
# By default libhtk prints a line on every htkTime_stop. Inside a timed loop that printing
# lands inside any enclosing timer, so the quiet mode (the course's HTK_USE_COURSERA build)
# keeps the entries and prints them all as JSON at exit instead.
option(COAST_HTK_QUIET "libhtk: print timers/logs once at exit instead of on every call" ON)

if(COAST_USE_HTK)
  if(NOT EXISTS "${HTK_DIR}/htk.h")
    message(FATAL_ERROR "COAST_USE_HTK is ON but ${HTK_DIR}/htk.h does not exist. "
                        "Set -DHTK_DIR=/path/to/libhtk.")
  endif()
  # Same sources as libhtk's own Makefile. That leaves out vendor/json11.cpp (which also does
  # not compile with GCC 13) and relies on the optimiser to delete libhtk's dead json11 calls
  # (HTK_USE_JSON11=0), so libhtk is always built optimised, as the course builds it, even in
  # a Debug build. Only libhtk: your own code still follows CMAKE_BUILD_TYPE.
  file(GLOB HTK_SOURCES CONFIGURE_DEPENDS "${HTK_DIR}/*.cpp")
  list(FILTER HTK_SOURCES EXCLUDE REGEX "_test\\.cpp$")
  add_library(htk STATIC ${HTK_SOURCES})
  # Built as the course builds it (C++11), and without the project-wide eigen_safety
  # force-include, which is for COAST's code only.
  set_target_properties(htk PROPERTIES CXX_STANDARD 11 COMPILE_OPTIONS "")
  target_compile_options(htk PRIVATE -O3 -w)   # -w: third-party code, don't drown our warnings
  target_include_directories(htk PUBLIC "${HTK_DIR}")
  # htk.h reads these too, so every user of the library must see the same values.
  target_compile_definitions(htk PUBLIC HTK_USE_JSON11=0 INTERFACE COAST_HAVE_HTK=1)
  if(COAST_HTK_QUIET)
    target_compile_definitions(htk PUBLIC HTK_USE_COURSERA)
  endif()
  target_link_libraries(htk PUBLIC m rt)
  message(STATUS "libhtk: ${HTK_DIR} (quiet=${COAST_HTK_QUIET})")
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
