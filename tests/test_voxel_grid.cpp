// Adapted from byu-magicc/coast cpp/tests/test_voxel_grid.cpp (TEST 1 only; the RingBuffer
// tests exercise a different grid that this repo does not include).
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <chrono>
#include <random>
#include <iostream>
#include "voxel_grid.hpp"

namespace trajectory_planner {
namespace mapping {
namespace tests {

// ==========================================
// TEST 1: SparseVoxelGrid Populate & Query
// ==========================================
TEST(VoxelGridTest, PopulateFromObstacles) {
    SparseVoxelGrid grid(1.0, 1.0);

    // Create a single 3x3x3 obstacle from (2,2,2) to (4,4,4)
    std::vector<ObstacleBox> obstacles;
    obstacles.push_back({{2.0, 2.0, 2.0}, {4.0, 4.0, 4.0}});

    // Inflate by 1.0 meter
    grid.update_from_obstacles(obstacles);

    // The raw obstacle should span voxels (2,2,2) to (4,4,4)
    EXPECT_TRUE(grid.is_occupied_raw(Eigen::Vector3i(2, 2, 2)));
    EXPECT_TRUE(grid.is_occupied_raw(Eigen::Vector3i(3, 3, 3)));
    EXPECT_TRUE(grid.is_occupied_raw(Eigen::Vector3i(4, 4, 4)));
    EXPECT_FALSE(grid.is_occupied_raw(Eigen::Vector3i(5, 5, 5)));

    // The inflated obstacle should span voxels (1,1,1) to (5,5,5)
    EXPECT_TRUE(grid.is_occupied_inflated(Eigen::Vector3i(1, 1, 1)));
    EXPECT_TRUE(grid.is_occupied_inflated(Eigen::Vector3i(5, 5, 5)));
    EXPECT_FALSE(grid.is_occupied_inflated(Eigen::Vector3i(6, 6, 6)));

    // Verify continuous bounds were saved
    EXPECT_EQ(grid.get_continuous_inflated_bounds().size(), 1);

    std::cout << "\n--- VoxelGrid Population Test ---" << std::endl;
    std::cout << "Raw voxels:     " << grid.num_raw() << std::endl;
    std::cout << "Inflated voxels: " << grid.num_inflated() << std::endl;
}


} // namespace tests
} // namespace mapping
} // namespace trajectory_planner
