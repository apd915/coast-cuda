# coast-voxelmap-cuda

CUDA acceleration of the LiDAR voxel map in [COAST](https://github.com/byu-magicc/coast),
benchmarked against COAST's CPU implementation on a Jetson Orin Nano with a Livox Mid-360.
ECEN 528 project.

COAST's pipeline has three stages: **(1) voxel map** → (2) front end (A*, Safe Flight Corridors)
→ (3) min-snap QP. This repository contains only stage 1: taking a LiDAR scan plus sensor origin
and producing the map the front end consumes. It holds COAST's CPU implementation (`coast_cpu/`)
and a GPU version (`coast_gpu/`) that runs inflation and the heat field as CUDA kernels, with
maps bit-identical to the CPU's (see [GPU implementation](#gpu-implementation)).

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

## Code flow

Three diagrams, from the outside in, each followed by a table with the details.
Line numbers are for `coast_cpu/src/voxel_grid.cpp`; the copy in `coast_gpu/` has one more line
before each function. Percentages are the CPU profile of `update_from_scan` on
`bench_open.cvms` (37.3 ms per scan, `perf`, December 2026).

### 1. From the LiDAR to the map

```mermaid
flowchart TD
    subgraph SENSOR["Sensor side: separate processes"]
        LIDAR["Livox Mid-360<br/>about 20k points every 100 ms, over UDP"]
        DRV["livox_ros_driver2<br/>started by launch/mid360_pointcloud.launch.py"]
        LIDAR --> DRV
    end

    subgraph LIVE["live/voxelmap_live.cpp: ROS 2 node, one thread"]
        CB["on_scan(msg)<br/>called once per PointCloud2 message"]
        PRE["Preprocess, about 0.4 ms<br/>drop non-finite and out-of-range points<br/>(Livox no-return points are 0,0,0)<br/>sensor FLU to body FRD to world NED with the static pose"]
        UFS1["update_from_scan(origin_, hits_) on grid_<br/>timed: the number being optimised"]
        WR["ScanWriter.write(origin, hits)<br/>only when record_path is set, not timed"]
        CB --> PRE
        PRE -- "origin_: sensor position, NED<br/>hits_: about 18k returns, NED, metres" --> UFS1
        PRE -.-> WR
    end

    subgraph REPLAY["bench/bench_cpu.cpp and bench_gpu.cpp"]
        CVMS[".cvms recording in results/"]
        LOAD["common::load_scans(path)<br/>all scans into memory before timing"]
        LOOP["common::replay_main of Grid<br/>common/replay_bench.hpp<br/>times each call, then stats, CSV, map dump"]
        UFS2["update_from_scan(origin, hits)"]
        CVMS --> LOAD --> LOOP --> UFS2
    end

    DRV -- "sensor_msgs/PointCloud2 on /livox/lidar<br/>float32 x, y, z in the sensor frame" --> CB
    WR -.-> CVMS
    UFS1 --> STATE
    UFS2 --> STATE
    STATE["SparseVoxelGrid state<br/>free, occupied raw, occupied inflated,<br/>inflated boxes, heat, KD-tree"]
    STATE --> FE["COAST front end, not in this repo<br/>A* search, safe flight corridors, smoother<br/>see diagram 3"]
```

On the vehicle the same work is split across COAST's nodes: roscopter's `lidar_preprocessor` does
the preprocessing, and `minimum_snap_manager::lidar_cb` calls `update_from_scan`, on the single
thread it shares with the 10 Hz replan and the 50 Hz setpoint dispatch.

### 2. Inside `update_from_scan`

Every box is a loop or function in `voxel_grid.cpp`; the text under each one is what it reads and
writes. Member variables end in `_`.

```mermaid
flowchart TD
    IN["update_from_scan(sensor_origin, hits), line 14<br/>in: sensor position and about 18k returns, NED"]
    RESET["Per-scan reset<br/>last_sensor_origin_ = sensor_origin<br/>changed_cells_.clear()"]
    IN --> RESET

    subgraph STEP1["Step 1: free space along every beam. 18 percent, 6.8 ms"]
        L1["Loop over hits, lines 37 to 46<br/>beam longer than map_window_radius_ (15 m)?<br/>then end it at the window edge"]
        RC["raycast_mark_free(origin, endpoint), line 221<br/>Amanatides-Woo walk, one voxel at a time<br/>from the sensor cell up to, not including, the return cell"]
        RCW["For every voxel the beam passes through:<br/>free_voxels_.insert(cell), new cells go to changed_cells_<br/>occupied_voxels_raw_.erase(cell), if it was there: occupied_dirty_ = true"]
        L1 --> RC --> RCW
    end

    subgraph STEP2["Step 2: returns are occupied. 1.8 percent, 0.7 ms"]
        L2["Loop over hits, lines 65 to 110<br/>skip returns beyond the window<br/>idx = to_index(hit)"]
        S2W["free_voxels_.erase(idx): a return beats a beam that grazed the cell<br/>occupied_voxels_raw_.insert(idx), if new: occupied_dirty_ = true<br/>depth fill behind the return: off, occupancy_thickness is 0"]
        L2 --> S2W
    end

    RESET --> L1
    RCW -- "all beams finished first" --> L2

    PQ{"10th scan since the last prune?<br/>lines 113 to 117"}
    PR["prune_to_window(origin), line 141. About 0 percent<br/>erase free and occupied cells more than 15 m from the sensor<br/>sets occupied_dirty_ if any occupied cell goes"]
    S2W --> PQ
    PQ -- yes --> PR
    PQ -- no --> DQ
    PR --> DQ

    DQ{"occupied_dirty_?<br/>line 132. True on almost every scan:<br/>beams clear occupied cells and returns re-add them"}
    DQ -- no --> OUT
    DQ -- yes --> INF

    subgraph REBUILD["rebuild_derived_from_occupied(), line 155. 78 percent, 29 ms"]
        INF["4a Inflation, lines 161 to 172. 9 percent, 3.4 ms<br/>for each occupied raw cell: box of plus or minus (half voxel + 0.79 m)<br/>= 5x5x5 cells into occupied_voxels_inflated_<br/>its box corners into continuous_inflated_bounds_"]
        HEAT["4b Heat field, lines 183 to 216. 63 percent, 23.5 ms<br/>for each occupied raw cell: 9x9x9 cell box (inflation + 1.0 m heat radius)<br/>skip cells found in occupied_voxels_inflated_<br/>d = distance from the obstacle centre - (half voxel + inflation)<br/>heat_[cell] = max(current, 1 - d / heat_radius)"]
        KD["4c rebuild_kdtree(), line 429. 5.6 percent, 2.1 ms<br/>centres of all inflated cells into inflated_centers_<br/>nanoflann KD-tree built over them into kdtree_"]
        INF -- "inflation loop finishes first" --> HEAT
        HEAT --> KD
    end

    KD --> OUT
    OUT["frontier_dirty_ = true, line 138<br/>the unknown frontier is only computed if someone asks for it"]
```

What each step needs from the ones before it (the ordering the CPU code relies on):

| Step | Reads | Writes | Needs finished first |
|---|---|---|---|
| 1 raycast | `hits`, `free_voxels_`, `occupied_voxels_raw_` | `free_voxels_`, `occupied_voxels_raw_` (erase), `changed_cells_`, `occupied_dirty_` | nothing |
| 2 mark returns | `hits` | `free_voxels_` (erase), `occupied_voxels_raw_` (insert), `changed_cells_`, `occupied_dirty_` | all of step 1, so a return always wins over a beam through the same cell |
| 3 prune | `free_voxels_`, `occupied_voxels_raw_`, sensor position | both sets (erase), `occupied_dirty_` | steps 1 and 2 |
| 4a inflation | `occupied_voxels_raw_` | `occupied_voxels_inflated_`, `continuous_inflated_bounds_` | the final occupied set of this scan |
| 4b heat | `occupied_voxels_raw_`, `occupied_voxels_inflated_` | `heat_` (combined with max) | all of 4a: heat skips inflated cells |
| 4c KD-tree | `occupied_voxels_inflated_` | `inflated_centers_`, `kdtree_` | all of 4a |

### 3. Who reads the map, and why

`update_from_scan` writes the map; COAST's planner then reads it between scans through these
functions. Any implementation that replaces `SparseVoxelGrid` in COAST has to keep providing them.

```mermaid
flowchart LR
    subgraph STATE["Map state left by update_from_scan"]
        FV["free_voxels_<br/>measured-empty cells"]
        OR["occupied_voxels_raw_<br/>cells with a return"]
        OI["occupied_voxels_inflated_<br/>obstacles grown by the drone size"]
        CIB["continuous_inflated_bounds_<br/>one box per occupied cell"]
        HT["heat_<br/>cost near obstacles"]
        KDT["kdtree_ over inflated_centers_"]
        CC["changed_cells_"]
    end

    subgraph QUERIES["Query functions, read-only"]
        Q1["is_free, get_free, is_unknown"]
        Q2["is_occupied_inflated, get_occupied_inflated"]
        Q3["heat_at, get_heat"]
        Q4["get_continuous_inflated_bounds"]
        Q5["is_occupied_radius, get_obstacles_in_radius,<br/>nearest_obstacle_distance"]
        Q6["get_occupied_raw"]
        Q7["get_unknown_frontier, lazy:<br/>runs compute_unknown_frontier() at line 277<br/>only when dirty and asked"]
    end

    FV --> Q1
    OR --> Q1
    OI --> Q2
    HT --> Q3
    CIB --> Q4
    KDT --> Q5
    OR --> Q6
    FV --> Q7
    OR --> Q7
    CC --> Q7

    Q1 --> FEND["front_end.cpp<br/>free and unknown space for the search<br/>and the corridors"]
    Q2 --> FEND
    Q2 --> ASTAR["astar_sfc.cpp<br/>A* path search"]
    Q3 --> ASTAR
    Q4 --> FEND
    Q5 --> SFC["front_end.cpp, dynamic_sfc.cpp<br/>obstacles near a point,<br/>to shape safe flight corridors"]
    Q5 --> MSM["minimum_snap_manager.cpp<br/>re-checks the planned path<br/>against the newest map"]
    Q6 --> MSM
```

| Query | Reads | Used by (COAST) | Why |
|---|---|---|---|
| `is_free`, `get_free`, `is_unknown` | `free_voxels_`, `occupied_voxels_raw_` | `front_end.cpp`, `minimum_snap_manager.cpp` | tell measured-empty space from never-seen space |
| `is_occupied_inflated`, `get_occupied_inflated` | `occupied_voxels_inflated_` | `front_end.cpp`, A* | is this cell flyable for a drone of this size |
| `heat_at`, `get_heat` | `heat_` | A* (`astar_sfc.cpp:312`), `front_end.cpp` | extra step cost near obstacles, so paths keep clearance |
| `get_continuous_inflated_bounds` | `continuous_inflated_bounds_` | `front_end.cpp` | exact obstacle boxes for line-of-sight checks in the smoother |
| `is_occupied_radius`, `get_obstacles_in_radius` | `kdtree_`, `inflated_centers_` | `front_end.cpp`, `dynamic_sfc.cpp`, `minimum_snap_manager.cpp` | obstacles near a point: corridor shaping, re-checking a path |
| `get_unknown_frontier` | `free_voxels_`, `occupied_voxels_raw_`, `changed_cells_` | inside `get_obstacles_in_radius`, only when `frontier_blocks_corridors` is on (off by default) | edge of explored space |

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
coast_gpu/     GPU implementation, built when CUDA is found (namespace mapping::gpu)
  include/voxel_grid_gpu.hpp  coast_cpu's header + the GPU state (GpuBuffers, kept opaque)
  include/eigen_safety_gpu.hpp  eigen_safety for nvcc's host pass only
  src/voxel_grid_gpu.cpp      the parts still on the CPU, compiled by g++ like coast_cpu
  src/voxel_grid_gpu.cu       GPU code: buffers, kernels for inflation (4a) and heat (4b)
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
| `gpu`, `cpu` | `true`, `false` | which implementations run on each scan (see the live demo below) |
| `input_topic` | `/livox/lidar` | PointCloud2 input |
| `min_range`, `max_range` | 0.1, 0 | metres; `max_range` 0 keeps everything |
| `downsample_voxel` | 0 | metres; 0 disables |
| `sensor_position_ned` | `[0, 0, 0]` | static sensor position, NED metres |
| `sensor_rpy_deg` | `[0, 0, 0]` | static body attitude |
| `voxel_resolution`, `inflation_radius`, `heat_radius`, `map_window_radius`, `occupancy_thickness` | 0.5, 0.79, 1.0, 15, 0 | map, as in `minimum_snap_manager` |
| `warmup_scans` | 10 | excluded from the summary |
| `max_scans` | 0 | stop after N scans; 0 runs until Ctrl-C |
| `report_every` | 10 | rolling report interval, scans |
| `time_frontier` | false | also time `get_unknown_frontier()` |
| `record_path` | empty | write processed scans to a `.cvms` file |
| `csv_path` | empty | per-scan timings |

## Live demo (GPU, CPU, RViz in any combination)

`launch/voxelmap_demo.launch.py` starts the Livox driver and `voxelmap_live`, which processes every
scan as it arrives (10 Hz) and logs each implementation's `update_from_scan` time once a second.
Needs ROS 2 and `~/livox_ws` sourced, and `build/voxelmap_live` built with CUDA for the GPU.

```bash
ros2 launch launch/voxelmap_demo.launch.py                       # GPU only, timings in the terminal
ros2 launch launch/voxelmap_demo.launch.py rviz:=true            # + RViz on the Jetson
ros2 launch launch/voxelmap_demo.launch.py cpu:=true rviz:=true  # GPU and CPU on the same scans + RViz
ros2 launch launch/voxelmap_demo.launch.py gpu:=false cpu:=true  # CPU only
```

| Argument | Default | Meaning |
|---|---|---|
| `gpu` / `cpu` | `true` / `false` | which implementations run on every scan; with both, each is timed separately on the same scan and their order alternates |
| `rviz` | `false` | start RViz with `launch/voxelmap_demo.rviz` (implies `publish`) |
| `publish` | same as `rviz` | publish `/voxelmap/{occupied,inflated,heat,hits}` (2 Hz) and a timing label (`/voxelmap/timing`), outside the timed region |
| `show` | `gpu` | whose map is published when both run: `gpu` or `cpu` (the label says which) |
| `replay` | (none) | stream a `.cvms` recording as the LiDAR (10 Hz, looping, `tools/replay_lidar.py`) instead of starting the driver |
| `phases` | `true` | time every phase: a live breakdown per implementation every second (terminal and RViz label) and a CPU-vs-GPU table on Ctrl-C (the CPU lane is the instrumented copy of `coast_cpu`'s code in `coast_gpu`, run with `set_use_gpu(false)`: bit-identical results, and it never loads the GPU driver) |
| `driver` | `true` | also start the Livox driver; `false` if it is already running |
| `memory_mode` | `explicit` | GPU memory mode (see above) |
| `sensor_position_ned`, `sensor_rpy_deg` | `[0, 0, -1]`, `[0, 0, 0]` | static LiDAR pose |
| `resolution`, `inflation`, `heat`, `window` | `0.5`, `0.79`, `1.0`, `15` | map size in metres (COAST's defaults); RViz draws boxes of `resolution` |
| `queue_depth` | `2` | scans queued while one is processed: when a scan takes longer than 100 ms, stale scans are skipped |

Fine-grained view of a small room (5 cm voxels, a one-voxel inflation shell, a one-voxel heat
aura; about 120 ms per scan on the GPU):

```bash
ros2 launch launch/voxelmap_demo.launch.py rviz:=true resolution:=0.05 inflation:=0.045 heat:=0.05 window:=5.0
```

Head-to-head on identical data: replay the same recording with each implementation on its own
(no GPU involvement at all in the CPU run), then both together:

```bash
ros2 launch launch/voxelmap_demo.launch.py rviz:=true replay:=results/bench_room.cvms                       # GPU only
ros2 launch launch/voxelmap_demo.launch.py rviz:=true replay:=results/bench_room.cvms gpu:=false cpu:=true  # CPU only
ros2 launch launch/voxelmap_demo.launch.py rviz:=true replay:=results/bench_room.cvms cpu:=true             # both
```

Add the map-size arguments to any of them for the 5 cm view. Measured on `bench_room.cvms`
(`jetson_clocks`):

| Map | CPU | GPU | Speedup |
|---|---|---|---|
| 0.5 m (COAST defaults), live replay at 10 Hz | 10.9 ms | 5.0 ms | 2.2x |
| 5 cm voxels, 4.5 cm inflation, 5 cm heat, 5 m window (`bench_*`) | 185 ms | 96 ms | 1.9x |

At 5 cm the three GPU kernels take about 1 ms of the GPU version's ~100 ms; the rest is raycasting
(41 ms), the KD-tree (24 ms) and converting results to the host sets (20 ms), all still on the CPU.

Avoid radii that are exact multiples of the resolution (e.g. 0.05 with 0.05 voxels): COAST's
box extents `to_index(centre +- reach)` then sit on a rounding edge and come out lopsided. The
GPU inflation kernel fits one voxel's box in one block, so the box can be at most 10 cells wide.

The map is published in a `ned` frame; a static transform hangs it under RViz's z-up `map` frame.
RViz shows the LiDAR returns (grey), occupied voxels (red), the inflation halo (solid orange; the
`inflated` topic leaves out the occupied cells it contains, so they do not z-fight) and the heat
field as a translucent blue-to-cyan aura, with the current per-scan times as a label above.
Untick *Inflated* to see the occupied voxels inside the shell.
Walk in front of the LiDAR: you appear as occupied voxels with a halo, and the space clears as you
move away.

- RViz on the Jetson competes with the map for CPU and GPU and raises the live timings. To keep
  them honest, run `publish:=true` on the Jetson and RViz on another machine on the same network
  (same `ROS_DOMAIN_ID`): `rviz2 -d launch/voxelmap_demo.rviz`.
- Running GPU and CPU together also shares the CPU; use it to compare visually, and take the
  measured numbers from the replay benchmarks.
- `voxelmap_live` itself takes the same parameters (`--ros-args -p gpu:=true -p cpu:=true ...`),
  plus `publish_rate`, `publish_source` (`gpu`/`cpu`), `record_path`, `csv_path`, `max_scans`.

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

`coast_gpu/` is a copy of the CPU map in namespace `trajectory_planner::mapping::gpu` (so both
classes link side by side), with steps 4a and 4b of `rebuild_derived_from_occupied` moved to
the GPU (`rebuild_on_gpu()`, `voxel_grid_gpu.cu`):

| Kernel | One thread per | Does |
|---|---|---|
| `inflate_kernel` | cell of an occupied voxel's inflation box (block = one voxel, `dim3(5,5,5)`) | marks the dense inflated flags (`atomicCAS`), appends each new cell once to the inflated list, marks the occupancy grid, writes the voxel's continuous bounds |
| `band_kernel` | (inflated cell, offset within +-2) | collects the non-inflated cells near the inflated set: a duplicate-free superset of the heat cells (the narrow band) |
| `heat_kernel` | candidate cell (gather) | scans its neighbourhood for the nearest occupied voxel and evaluates the CPU's heat formula once, in double |

All three work on one dense box around the occupied voxels (bounding box + 8-cell margin,
recomputed every scan). The host packs `occupied_voxels_raw_` into an array, launches, copies the
lists back and unpacks them into the `unordered_set` / `unordered_map` the front end reads.
Raycasting, marking, pruning and the KD-tree are still on the CPU.

Results are bit-identical to `coast_cpu` on every scan of both recordings (inflated set, heat
values, continuous bounds, free and occupied sets), with heat on and off. The heat value matches
exactly because the max over voxels equals the value from the nearest voxel, and the squared
distance is an exact multiple of the resolution, so the CPU's double arithmetic is reproduced.

Why `voxel_grid_gpu.cpp` exists: the same CPU code compiled through nvcc rounds differently from
the g++-compiled baseline (Eigen takes different code paths under nvcc), which made the
raycasting disagree with the CPU on about 40% of scans even before any GPU work. Keeping all
CPU logic in a g++-compiled file removes that.

Saved output of every benchmark, with a script to reproduce it, is in [`benchmarks/`](benchmarks/).

Current results on `bench_open.cvms` (`sudo jetson_clocks`, 3 passes, 870 scans):

| | CPU | GPU | Speedup |
|---|---|---|---|
| `update_from_scan` mean / p95 | 37.3 / 40.6 ms | 12.0 / 13.4 ms | 3.1x |
| inflation + heat (4a + 4b), incl. copies and unpacking | 28.3 ms | 2.2 ms | 12.7x |
| inflation + heat kernels only | 28.3 ms | 0.52 ms | ~55x |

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

### Memory modes

`bench_gpu --mem explicit|zerocopy|managed` (or `set_memory_mode()` on the GPU class) chooses how
the buffers exchanged with the CPU every scan are allocated: the packed occupied voxels going in;
the inflated list, heat entries and bounds coming out. GPU-only scratch (dense flags, occupancy
grid, candidates) and the small counters stay in device memory in every mode.

| Mode | Allocation | Copies |
|---|---|---|
| `explicit` (default) | `cudaMalloc` + `cudaMemcpy` | yes, both ways |
| `zerocopy` | pinned, mapped host memory (`cudaHostAlloc(..., cudaHostAllocMapped)`) | none: the GPU reads and writes host memory directly |
| `managed` | `cudaMallocManaged` | none: the driver keeps CPU and GPU coherent |

All three give maps bit-identical to the CPU. `bench_gpu` prints the device it runs on
(integrated or discrete, `canMapHostMemory`, `concurrentManagedAccess`) so results are
self-describing.

Jetson Orin Nano (integrated, shared DRAM), `bench_open.cvms`, `jetson_clocks`, 870 scans, ms per
scan:

| | explicit | zerocopy | managed |
|---|---|---|---|
| `update_from_scan` mean (no timers) | 12.11 | 12.03 | 12.19 |
| p95 | 13.47 | 14.23 | 14.06 |
| copy in + clear | 0.47 | 0.47 | 0.48 |
| kernels (inflate + band + heat) | 0.56 | 0.53 | 0.77 |
| copy out | 0.17 | 0.05 | 0.05 |
| unpack into host set/map | 1.03 | 1.03 | 1.02 |

- Zero-copy removes the copy-out without slowing the kernels: the cheapest on shared memory.
- Managed memory also removes it, but each kernel gets slower (driver coherence work around
  launches on Tegra), so it comes out last.
- "copy in + clear" is the same in every mode: it is almost all `cudaMemset` of the dense
  scratch grids, not the input copy.
- Overall the mode moves the total by about 1% here; on a discrete GPU (PCIe) expect a bigger
  spread, with zero-copy likely hurting.

On another machine (e.g. a laptop RTX 4060, sm_89):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89      # or native
cmake --build build -j
./build/bench_cpu results/bench_open.cvms --repeat 3
for m in explicit zerocopy managed; do ./build/bench_gpu results/bench_open.cvms --repeat 3 --mem $m; done
```

### Per-phase timing

`coast_gpu` marks each step with `COAST_PHASE_START(kind, "name")` / `COAST_PHASE_STOP(kind, "name")`
(`common/phase_timer.hpp`): `1 raycast`, `2 mark returns`, `3 prune`, `4c kd-tree`, and for 4a/4b
either the GPU phases (`4ab pack`, `4ab copy in + clear`, `4a inflate kernel`, `4b band kernel`,
`4b heat kernel`, `4ab copy out`, `4a unpack`, `4b unpack`) or, with `set_use_gpu(false)`, the
original CPU code (`4a inflation`, `4b heat`). Kinds are htk's `Compute`, `Copy`, `GPU`, `Generic`.

The timers are off until enabled at run time (each macro then costs one branch):

```bash
./build/bench_gpu results/bench_open.cvms --phases             # per-phase table after the summary
ros2 launch launch/voxelmap_demo.launch.py replay:=results/bench_room.cvms cpu:=true   # table on Ctrl-C
```

They use `std::chrono`; in a `-DCOAST_USE_HTK=ON` build they also record through libhtk
(`htkTimer_start` / `htkTimer_stop`), and `bench_gpu` there prints the table without `--phases`.
Once GPU code has run, each START and STOP calls `cudaDeviceSynchronize()` first, so a phase holds
exactly the GPU work launched inside it (phases never overlap; take end-to-end numbers with the
timers off). libhtk's timer list is cleared after every scan, since its start walks the whole
list.

Compiling `voxel_grid_gpu.cu` with nvcc takes several minutes and a lot of memory on the Orin
(Eigen and nanoflann are heavy for it); close other large programs if the build runs out of RAM.

## License

COAST is BSD-3-Clause (© 2026 Brigham Young University), see `LICENSE`. nanoflann is
BSD-2-Clause, see `licenses/NANOFLANN-LICENSE`.
