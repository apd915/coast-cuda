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
# GPU implementation (coast_gpu/) and its replay benchmark. Built when a CUDA compiler is
# found; otherwise skipped, and everything above still builds. The GPU class lives in
# namespace trajectory_planner::mapping::gpu, so it can be linked next to the CPU one.
# ------------------------------------------------------------------------------------------
option(COAST_USE_CUDA "Build the GPU implementation when a CUDA compiler is available" ON)
if(COAST_USE_CUDA)
  # JetPack installs nvcc in /usr/local/cuda/bin, which is often not on PATH. Use it when
  # nothing else names a compiler (-DCMAKE_CUDA_COMPILER, $CUDACXX, or nvcc on PATH).
  find_program(_coast_nvcc_on_path nvcc)
  if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND NOT _coast_nvcc_on_path
     AND EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc CACHE FILEPATH "CUDA compiler" FORCE)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
endif()
if(COAST_USE_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87 CACHE STRING "GPU architectures to build for (87 = Orin)")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)

  # voxel_grid_gpu.cpp: the CPU-side logic, compiled by g++ exactly like coast_cpu so it rounds
  # identically (through nvcc, Eigen takes different code paths and the maps drift apart).
  # voxel_grid_gpu.cu: GPU code only.
  add_library(coast_voxelmap_gpu STATIC coast_gpu/src/voxel_grid_gpu.cpp
                                        coast_gpu/src/voxel_grid_gpu.cu)
  target_include_directories(coast_voxelmap_gpu PUBLIC coast_gpu/include coast_cpu/deps)
  target_link_libraries(coast_voxelmap_gpu PUBLIC Eigen3::Eigen CUDA::cudart)
  # The same eigen_safety force-include as the CPU baseline, so host code is built alike;
  # the wrapper skips it in nvcc's device pass (see coast_gpu/include/eigen_safety_gpu.hpp).
  if(COAST_EIGEN_SAFETY)
    target_compile_options(coast_voxelmap_gpu PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/coast_gpu/include/eigen_safety_gpu.hpp>")
  endif()

  # Phase timers for the GPU code (common/phase_timer.hpp: COAST_PHASE_START/STOP).
  # With COAST_USE_HTK they record through libhtk and bench_gpu prints a per-phase summary;
  # without it they compile to nothing.
  if(COAST_USE_HTK)
    add_library(coast_phase_timer STATIC common/phase_timer.cpp)
    target_include_directories(coast_phase_timer PUBLIC common)
    target_link_libraries(coast_phase_timer PUBLIC htk PRIVATE CUDA::cudart)
    target_compile_definitions(coast_phase_timer PRIVATE COAST_PHASE_CUDA_SYNC)
  else()
    add_library(coast_phase_timer INTERFACE)
    target_include_directories(coast_phase_timer INTERFACE common)
  endif()
  target_link_libraries(coast_voxelmap_gpu PUBLIC coast_phase_timer)

  add_executable(bench_gpu bench/bench_gpu.cpp)
  target_link_libraries(bench_gpu PRIVATE voxelmap_common coast_voxelmap_gpu)
  message(STATUS "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: building coast_voxelmap_gpu and bench_gpu "
                 "for sm_${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "CUDA not used: skipping coast_voxelmap_gpu and bench_gpu")
endif()

# ------------------------------------------------------------------------------------------
# Live node: Livox PointCloud2 -> voxel map. Built when ROS 2 is sourced.
# ------------------------------------------------------------------------------------------
find_package(rclcpp QUIET)
find_package(sensor_msgs QUIET)
find_package(visualization_msgs QUIET)
if(rclcpp_FOUND AND sensor_msgs_FOUND AND visualization_msgs_FOUND)
  add_executable(voxelmap_live live/voxelmap_live.cpp)
  target_link_libraries(voxelmap_live PRIVATE voxelmap_common rclcpp::rclcpp
                        ${sensor_msgs_TARGETS} ${visualization_msgs_TARGETS})
  # With CUDA, the node can run the GPU map too (parameter gpu:=true, the default).
  if(TARGET coast_voxelmap_gpu)
    target_link_libraries(voxelmap_live PRIVATE coast_voxelmap_gpu)
    target_compile_definitions(voxelmap_live PRIVATE COAST_HAVE_GPU)
  endif()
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
