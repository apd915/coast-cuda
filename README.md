# coast-voxelmap-cuda

CUDA acceleration of the LiDAR voxel map in [COAST](https://github.com/byu-magicc/coast),
benchmarked against COAST's CPU implementation on a Jetson Orin Nano with a Livox Mid-360.
ECEN 528 project.

COAST's pipeline has three stages: **(1) voxel map** → (2) front end (A*, Safe Flight Corridors)
→ (3) min-snap QP. This repository contains only stage 1: taking a LiDAR scan plus sensor origin
and producing the map the front end consumes. It currently holds the CPU baseline; the GPU
implementation is to be added.

## What stage 1 does per scan

`SparseVoxelGrid::update_from_scan(sensor_origin, hits)`:

1. **Raycast** every beam (Amanatides–Woo) from the sensor to its return; traversed cells become
   FREE and lose any occupancy. Beams are clamped to the rolling map window.
2. **Mark returns OCCUPIED**, optionally with depth fill behind each return (`occupancy_thickness`).
3. **Prune** cells outside the window (every 10 scans).
4. **Rebuild derived structures** whenever occupancy changed: the **inflated** occupied set, the
   **heat field** (proximity cost around the inflated set) and a **KD-tree** over the inflated
   cell centres.
5. The **unknown frontier** is computed lazily, only when the front end asks for it.

## Layout

```
coast_cpu/     CPU baseline, copied UNMODIFIED from byu-magicc/coast @ a7780e0
  include/voxel_grid.hpp      SparseVoxelGrid
  include/eigen_safety.hpp    force-included, as in COAST's roscopter build
  src/voxel_grid.cpp
  deps/nanoflann.hpp
common/        shared by the tools below
  grid_config.hpp   grid setup, matching roscopter's minimum_snap_manager
  replay_bench.hpp  the replay loop, timing and map dump used by both bench_cpu and bench_gpu
  scan_io.*         .cvms scan recordings (sensor origin + NED hits per scan)
  stats.hpp         mean / median / p95 / max
live/
  voxelmap_live.cpp ROS 2 node: Livox PointCloud2 -> preprocessing -> voxel map, timed per scan
coast_gpu/     GPU implementation (to be written), built when CUDA is found
  include/voxel_grid_gpu.hpp  starts as a copy of coast_cpu's header, in namespace mapping::gpu
  include/eigen_safety_gpu.hpp  eigen_safety for nvcc's host pass only
  src/voxel_grid_gpu.cu       starts as a copy of coast_cpu's voxel_grid.cpp
bench/
  bench_cpu.cpp     replays a .cvms recording through the CPU voxel map, timed per scan
  bench_gpu.cpp     the same replay through the GPU voxel map
launch/
  mid360_pointcloud.launch.py   Livox driver in PointCloud2 mode, without RViz
tests/         COAST's voxel-map unit tests (test_voxel_grid TEST 1, test_occupancy_thickness)
```

The files in `coast_cpu/` are kept byte-identical to upstream so the baseline can be diffed
against COAST at any time. Don't edit them.

## Build

Requirements: CMake ≥ 3.18, a C++17 compiler, Eigen 3 (`libeigen3-dev`), ROS 2 Jazzy for the live
node, and optionally GoogleTest (`libgtest-dev`).

```bash
source /opt/ros/jazzy/setup.bash     # without it, everything except voxelmap_live is built
cmake -S . -B build
cmake --build build -j2              # -j2: the Orin Nano has no RAM to spare
./build/test_voxelmap
```

## Running on live LiDAR data

The voxel map runs on real Mid-360 scans. COAST's input path (roscopter's `lidar_preprocessor`)
expects `sensor_msgs/PointCloud2` on `/livox/lidar`, which the Livox driver publishes only with
`xfer_format: 0`. `launch/mid360_pointcloud.launch.py` starts the driver that way, without RViz:

```bash
# Terminal 1: LiDAR driver (needs ~/livox_ws sourced)
source ~/livox_ws/install/setup.bash
ros2 launch ~/coast-voxelmap-cuda/launch/mid360_pointcloud.launch.py

# Terminal 2: live voxel map
./build/voxelmap_live --ros-args \
    -p sensor_position_ned:="[0.0, 0.0, -1.0]" \
    -p max_scans:=300 \
    -p record_path:=results/bench_room.cvms \
    -p csv_path:=results/bench_room_live.csv
```

Per scan, `voxelmap_live` does what COAST does on the vehicle:

1. **Preprocess** as `lidar_preprocessor` does: drop non-finite points and points outside
   `[min_range, max_range]`, convert sensor FLU → body FRD → world NED, optionally downsample.
2. **Update the map** as `minimum_snap_manager::lidar_cb` does: `update_from_scan(origin, hits)`.

Both are timed separately. It logs a rolling report every `report_every` scans and a summary on
exit (Ctrl-C or `max_scans`).

The sensor pose is **static**, set by `sensor_position_ned` (metres) and `sensor_rpy_deg`, for a
LiDAR sitting still on the bench. On the vehicle, `lidar_preprocessor` takes the pose from the
state estimate instead.

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `/livox/lidar` | PointCloud2 input |
| `min_range`, `max_range` | 0.1, 0 | metres; `max_range` 0 keeps everything |
| `downsample_voxel` | 0 | metres; 0 disables |
| `sensor_position_ned` | `[0, 0, 0]` | static sensor position, NED metres |
| `sensor_rpy_deg` | `[0, 0, 0]` | static body attitude |
| `voxel_resolution`, `inflation_radius`, `heat_radius`, `map_window_radius`, `occupancy_thickness` | 0.5, 0.79, 1.0, 15, 0 | map, as in `minimum_snap_manager` |
| `warmup_scans` | 10 | excluded from the summary |
| `max_scans` | 0 | stop after N scans; 0 runs until Ctrl-C |
| `report_every` | 50 | rolling report interval, scans |
| `time_frontier` | false | also time `get_unknown_frontier()` |
| `record_path` | empty | write processed scans to a `.cvms` file |
| `csv_path` | empty | per-scan timings |

## Replaying a recording

Live timings depend on what the LiDAR saw during that run. To compare implementations on identical
input, record once with `record_path` and replay:

```bash
./build/bench_cpu results/bench_room.cvms
./build/bench_cpu results/bench_room.cvms --repeat 5 --csv results/cpu.csv
./build/bench_cpu results/bench_room.cvms --dump-dir results/cpu_map
./build/bench_cpu --help
```

**Clocks.** The Orin Nano's default `schedutil` governor varies the CPU between ~0.7 and 1.7 GHz.
At 10 Hz the CPU idles between scans and stays at low clocks, so live timings come out about 2.4×
higher than a replay of the same scans (25 ms vs 10.4 ms on the first bench recording). For
comparable numbers, lock the clocks with `sudo jetson_clocks` before timing, and compare
replays against replays.

`--dump-dir` writes the final map as sorted cell lists (`free.txt`, `occupied_raw.txt`,
`occupied_inflated.txt`, `heat.txt`), for checking that another implementation produces the same
map from the same recording.

## Course timing library (libhtk), optional

The ECEN 528 lab library is not part of this repository. With a local copy (by default at
`hpc-labs/libhtk`, which is git-ignored), turn it on with:

```bash
cmake -S . -B build -DCOAST_USE_HTK=ON                     # or -DHTK_DIR=/path/to/libhtk
```

This adds a static library target `htk`. A target that links it
(`target_link_libraries(<target> PRIVATE htk)`) can `#include "htk.h"`, sees `COAST_HAVE_HTK=1`,
and must call `htk_init(&argc, &argv)` before using `htkTime_start` / `htkTime_stop`.

| Option | Default | Meaning |
|---|---|---|
| `COAST_USE_HTK` | OFF | build libhtk and provide the `htk` target |
| `HTK_DIR` | `hpc-labs/libhtk` | libhtk source directory |
| `COAST_HTK_QUIET` | ON | keep timer/log entries and print them as JSON at exit (the course's `HTK_USE_COURSERA` build) instead of printing on every `htkTime_stop`, which would land inside any enclosing timer; OFF gives the labs' print-on-every-call behaviour |

libhtk is always compiled with `-O3`, even in Debug builds. It needs the optimizer to remove its
unused JSON code: its bundled `json11.cpp` is left out, as in the course Makefile, and doesn't
compile with GCC 13 anyway. Your own code still follows `CMAKE_BUILD_TYPE`.

Every `htkTime_start`/`htkTime_stop` pair adds an entry that is never freed, and each start walks
all earlier entries inside the timed interval: about 35 µs per pair over the first 10k pairs,
growing to about 670 µs by 50k. Use it for a few coarse phases per scan, not for fine-grained
timing in long runs.

## GPU implementation

`coast_gpu/` starts as a copy of the CPU map: `voxel_grid_gpu.cu` and `voxel_grid_gpu.hpp` are
`coast_cpu`'s files with only the namespace (`trajectory_planner::mapping::gpu`) and include
paths changed, so both classes can be linked side by side. Until the GPU work is written,
`bench_gpu` therefore runs the CPU algorithm compiled by nvcc.

CMake builds `coast_voxelmap_gpu` and `bench_gpu` when it finds a CUDA compiler (on `PATH`,
`$CUDACXX`, `-DCMAKE_CUDA_COMPILER`, or JetPack's `/usr/local/cuda/bin/nvcc`), for
`CMAKE_CUDA_ARCHITECTURES` 87 (Orin) by default. Without CUDA, or with `-DCOAST_USE_CUDA=OFF`,
everything else still builds. The CUDA toolkit installs with `sudo apt install cuda-toolkit-13-2`.

Compare the two on the same recording:

```bash
./build/bench_cpu results/bench_open.cvms --repeat 3 --dump-dir results/map_cpu
./build/bench_gpu results/bench_open.cvms --repeat 3 --dump-dir results/map_gpu
diff -r results/map_cpu results/map_gpu      # empty output: identical maps
```

Compiling `voxel_grid_gpu.cu` with nvcc takes several minutes and a lot of memory on the Orin
(Eigen and nanoflann are heavy for it); close other large programs if the build runs out of RAM.

## License

COAST is BSD-3-Clause (© 2026 Brigham Young University), see `LICENSE`. nanoflann is
BSD-2-Clause, see `licenses/NANOFLANN-LICENSE`.
