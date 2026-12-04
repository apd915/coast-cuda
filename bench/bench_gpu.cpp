// Replay benchmark, GPU: times the GPU implementation (coast_gpu/) on a recorded scan sequence,
// with exactly the same loop, options and output as bench_cpu (common/replay_bench.hpp).
//
// Compare the two on the same recording:
//   ./build/bench_cpu results/bench_open.cvms --repeat 3 --dump-dir results/map_cpu
//   ./build/bench_gpu results/bench_open.cvms --repeat 3 --dump-dir results/map_gpu
//   diff -r results/map_cpu results/map_gpu

#include "replay_bench.hpp"
#include "voxel_grid_gpu.hpp"

#include <cuda_runtime.h>

#include <cstdio>

int main(int argc, char** argv) {
    // A binary built with CUDA can still run where no usable GPU is present; say so up front
    // rather than failing inside the first kernel launch.
    int devices = 0;
    const cudaError_t err = cudaGetDeviceCount(&devices);
    if (err != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "bench_gpu: no usable CUDA device (%s)\n",
                     err != cudaSuccess ? cudaGetErrorString(err) : "0 devices");
        return 1;
    }
    return common::replay_main<trajectory_planner::mapping::gpu::SparseVoxelGrid>(argc, argv,
                                                                                  "GPU");
}
