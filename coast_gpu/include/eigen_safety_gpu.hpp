#pragma once
// Force-included into the GPU library's CUDA sources (see CMakeLists.txt), in place of
// coast_cpu/include/eigen_safety.hpp.
//
// nvcc compiles every .cu file twice: once for the host (CPU) and once for the device (GPU).
// eigen_safety.hpp makes eigen_assert throw a C++ exception, and Eigen marks much of itself as
// callable from device code -- where exceptions do not exist, so the device pass fails with
// "device code does not support exception handling". Apply it to the host pass only: host code
// then behaves exactly like the CPU baseline, and device code keeps Eigen's default assert.
#if !defined(__CUDA_ARCH__)
#include "../../coast_cpu/include/eigen_safety.hpp"
#endif
