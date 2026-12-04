// Replay benchmark, CPU: times COAST's SparseVoxelGrid::update_from_scan on a recorded scan
// sequence (a .cvms file written by voxelmap_live from the real LiDAR).
//
// Replaying a recording, rather than timing live, gives every run identical input, so runs can
// be repeated and compared against bench_gpu scan for scan. The loop itself is in
// common/replay_bench.hpp, shared with bench_gpu. Run with --help for the options.

#include "replay_bench.hpp"
#include "voxel_grid.hpp"

int main(int argc, char** argv) {
    return common::replay_main<trajectory_planner::mapping::SparseVoxelGrid>(argc, argv, "CPU");
}
