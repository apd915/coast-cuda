// Replay benchmark, GPU: times the GPU implementation (coast_gpu/) on a recorded scan sequence,
// with exactly the same loop, options and output as bench_cpu (common/replay_bench.hpp).
//
// Compare the two on the same recording:
//   ./build/bench_cpu results/bench_open.cvms --repeat 3 --dump-dir results/map_cpu
//   ./build/bench_gpu results/bench_open.cvms --repeat 3 --dump-dir results/map_gpu
//   diff -r results/map_cpu results/map_gpu
//
// --mem explicit|zerocopy|managed picks how per-scan input/output buffers are allocated
// (MemoryMode in voxel_grid_gpu.hpp); the default is explicit (cudaMalloc + cudaMemcpy).
//
// --phases (always on in a -DCOAST_USE_HTK=ON build) also prints a per-phase breakdown from the
// timers in coast_gpu (COAST_PHASE_START / COAST_PHASE_STOP, common/phase_timer.hpp).

#include "phase_timer.hpp"
#include "replay_bench.hpp"
#include "voxel_grid_gpu.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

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

    // --mem explicit|zerocopy|managed (bench_gpu only), removed before the shared option parser.
    using trajectory_planner::mapping::gpu::MemoryMode;
    MemoryMode mode = MemoryMode::Explicit;
    std::vector<char*> args;
    for (int i = 0; i < argc; ++i) {
        if (std::string(argv[i]) == "--phases") {
            coast_phase::set_enabled(true);
            continue;
        }
        if (std::string(argv[i]) == "--mem") {
            if (i + 1 >= argc || !trajectory_planner::mapping::gpu::parse_memory_mode(argv[i + 1], mode)) {
                std::fprintf(stderr, "bench_gpu: --mem takes explicit, zerocopy or managed\n");
                return 2;
            }
            ++i;
            continue;
        }
        args.push_back(argv[i]);
    }
    int n_args = static_cast<int>(args.size());
    char** arg_v = args.data();
    std::printf("[GPU] %s\n[GPU] memory mode: %s\n",
                trajectory_planner::mapping::gpu::gpu_device_summary().c_str(),
                trajectory_planner::mapping::gpu::to_string(mode));

#ifdef COAST_HAVE_HTK
    coast_phase::set_enabled(true);   // libhtk build: per-phase table always on, as before
#endif
    coast_phase::init(&n_args, &arg_v);
    coast_phase::set_lane("GPU");
    const int rc = common::replay_main<trajectory_planner::mapping::gpu::SparseVoxelGrid>(
        n_args, arg_v, "GPU",
        [](std::size_t, bool counted, double update_ms) {
            coast_phase::after_scan(counted, update_ms);
        },
        [mode](trajectory_planner::mapping::gpu::SparseVoxelGrid& g) { g.set_memory_mode(mode); });
    if (rc == 0) coast_phase::report();
    return rc;
}
