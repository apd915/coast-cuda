#pragma once
// One place for how the voxel map is configured, so the live node and the replay benchmark build
// exactly the same grid. Defaults match roscopter's minimum_snap_manager with
// forest_benchmark.yaml.

#include "voxel_grid.hpp"

namespace common {

struct GridConfig {
    double resolution = 0.5;    // voxel_resolution
    double inflation = 0.79;    // drone_physical_radius 0.49 + obstacle_margin 0.30
    double heat_radius = 1.0;   // heat_radius; <= 0 disables the field
    double window = 15.0;       // map_window_radius
    double thickness = 0.0;     // occupancy_thickness
};

// Mirrors minimum_snap_manager's constructor. heat_radius is set by COAST's front end
// (front_end.cpp), which this repo does not include, so it is applied here instead.
// Grid is the CPU SparseVoxelGrid by default; any class with the same constructor and setters
// (e.g. the GPU version) can be built the same way with make_grid<OtherGrid>(config).
template <class Grid = trajectory_planner::mapping::SparseVoxelGrid>
Grid make_grid(const GridConfig& c) {
    Grid grid(c.resolution, c.inflation);
    grid.set_accumulate(true, c.window);
    grid.set_occupancy_thickness(c.thickness);
    grid.set_heat_radius(c.heat_radius);
    return grid;
}

}  // namespace common
