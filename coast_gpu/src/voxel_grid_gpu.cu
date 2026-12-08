// GPU code of the GPU implementation: device buffers, kernels, and the host functions that drive
// them. Everything else (still CPU logic) is in voxel_grid_gpu.cpp, compiled by g++, because the
// same CPU code compiled through nvcc rounds differently from the coast_cpu baseline.
#include "voxel_grid_gpu.hpp"
#include "phase_timer.hpp"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace trajectory_planner {
namespace mapping {
namespace gpu {

// ==========================================
// GPU state and kernels
// ==========================================
#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        const cudaError_t err_ = (call);                                                          \
        if (err_ != cudaSuccess)                                                                  \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) +    \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));         \
    } while (0)

// Device buffers, allocated on first use and grown when a scan needs more; reused every scan
// (cudaMalloc per scan would cost more than the work). All per-cell arrays index the same dense
// box (origin + size, x fastest), recomputed every scan around the occupied voxels.
struct GpuBuffers {
    // inputs
    int3*          d_occ        = nullptr;  // packed occupied voxels (world voxel indices)
    // 4a: inflation
    unsigned char* d_occ_grid   = nullptr;  // dense: 1 = occupied (read by the heat kernel)
    unsigned int*  d_infl_flag  = nullptr;  // dense: 1 = inflated. 32-bit: atomicCAS has no byte form
    int*           d_infl_list  = nullptr;  // dense indices of inflated cells, duplicate-free
    double*        d_bounds     = nullptr;  // 6 doubles per occupied voxel: lo xyz, hi xyz
    // 4b: heat
    unsigned int*  d_cand_flag  = nullptr;  // dense: 1 = already a heat candidate
    int*           d_cand_list  = nullptr;  // candidate cells (narrow band around the inflated set)
    int*           d_heat_idx   = nullptr;  // heat output: dense index ...
    float*         d_heat_val   = nullptr;  //   ... and value, one entry per cell with heat
    unsigned int*  d_counts     = nullptr;  // [0] inflated, [1] candidates, [2] heat entries
    size_t occ_cap = 0, cell_cap = 0;

    // Host staging, kept between scans to avoid reallocating.
    std::vector<int3> occ_list;
    std::vector<int> infl_list, heat_idx;
    std::vector<float> heat_val;
    std::vector<double> bounds;

    void reserve(size_t n_occ, size_t n_cells) {
        if (n_occ > occ_cap) {
            occ_cap = n_occ + n_occ / 2;
            CUDA_CHECK(cudaFree(d_occ));
            CUDA_CHECK(cudaFree(d_bounds));
            CUDA_CHECK(cudaMalloc(&d_occ, occ_cap * sizeof(int3)));
            CUDA_CHECK(cudaMalloc(&d_bounds, occ_cap * 6 * sizeof(double)));
        }
        if (n_cells > cell_cap) {
            cell_cap = n_cells + n_cells / 2;
            for (void* p : {(void*)d_occ_grid, (void*)d_infl_flag, (void*)d_infl_list,
                            (void*)d_cand_flag, (void*)d_cand_list, (void*)d_heat_idx,
                            (void*)d_heat_val})
                CUDA_CHECK(cudaFree(p));
            // every list holds at most one entry per cell
            CUDA_CHECK(cudaMalloc(&d_occ_grid, cell_cap * sizeof(unsigned char)));
            CUDA_CHECK(cudaMalloc(&d_infl_flag, cell_cap * sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_infl_list, cell_cap * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_cand_flag, cell_cap * sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&d_cand_list, cell_cap * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_heat_idx, cell_cap * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_heat_val, cell_cap * sizeof(float)));
        }
        if (!d_counts) CUDA_CHECK(cudaMalloc(&d_counts, 3 * sizeof(unsigned int)));
    }
    ~GpuBuffers() {   // no throwing in a destructor
        for (void* p : {(void*)d_occ, (void*)d_occ_grid, (void*)d_infl_flag, (void*)d_infl_list,
                        (void*)d_bounds, (void*)d_cand_flag, (void*)d_cand_list,
                        (void*)d_heat_idx, (void*)d_heat_val, (void*)d_counts})
            cudaFree(p);
    }
};

// Dense index of a world cell in the box (x fastest).
__device__ __forceinline__ int dense_index(int x, int y, int z, int3 origin, int3 size) {
    return (x - origin.x) + size.x * ((y - origin.y) + size.y * (z - origin.z));
}

// ---------------------------------------------------------------------------------------------
// 4a. One block per occupied voxel, one thread per cell of its inflation box
// (blockDim = side^3, threadIdx.x -> dx so neighbouring threads hit neighbouring cells).
// ---------------------------------------------------------------------------------------------
__global__ void inflate_kernel(const int3* occ, int3 origin, int3 size, int box_lo,
                               unsigned char* occ_grid, unsigned int* flag, int* list,
                               unsigned int* count, double* bounds,
                               double res, double half, double half_plus_inflation) {
    const int3 v = occ[blockIdx.x];             // my occupied voxel (same for the whole block)
    const int dx = box_lo + (int)threadIdx.x;   // my offset in its box
    const int dy = box_lo + (int)threadIdx.y;
    const int dz = box_lo + (int)threadIdx.z;
    const int i = dense_index(v.x + dx, v.y + dy, v.z + dz, origin, size);

    if (atomicCAS(&flag[i], 0u, 1u) == 0u) {    // first thread to reach this cell
        const unsigned int slot = atomicAdd(count, 1u);
        list[slot] = i;
    }

    if (dx == 0 && dy == 0 && dz == 0) occ_grid[i] = 1;   // the voxel itself, for the heat step

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        // Same arithmetic as the CPU's to_center() and (half + inflation_radius_).
        double* b = bounds + 6 * blockIdx.x;
        const double cx = v.x * res + half, cy = v.y * res + half, cz = v.z * res + half;
        b[0] = cx - half_plus_inflation; b[1] = cy - half_plus_inflation; b[2] = cz - half_plus_inflation;
        b[3] = cx + half_plus_inflation; b[4] = cy + half_plus_inflation; b[5] = cz + half_plus_inflation;
    }
}

// ---------------------------------------------------------------------------------------------
// 4b, part 1: narrow band. One thread per (inflated cell, band offset). Every heat cell lies
// within [band_lo, band_hi] of some inflated cell (+-2 with the defaults), so marking the
// non-inflated cells of each band gives a duplicate-free superset of the heat cells.
// ---------------------------------------------------------------------------------------------
__global__ void band_kernel(const int* infl_list, int n_infl, int band_lo, int band_side,
                            int3 size, const unsigned int* infl_flag, unsigned int* cand_flag,
                            int* cand_list, unsigned int* cand_count) {
    const int per = band_side * band_side * band_side;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)n_infl * per) return;        // spare threads in the last block
    const int o = (int)(t % per);
    const int dx = band_lo + o % band_side;     // dx fastest: neighbouring threads, neighbouring cells
    const int dy = band_lo + (o / band_side) % band_side;
    const int dz = band_lo + o / (band_side * band_side);
    const int i = infl_list[t / per] + dx + size.x * (dy + size.y * dz);

    if (infl_flag[i]) return;                   // inflated cells get no heat
    if (atomicCAS(&cand_flag[i], 0u, 1u) == 0u) {
        const unsigned int slot = atomicAdd(cand_count, 1u);
        cand_list[slot] = i;
    }
}

// ---------------------------------------------------------------------------------------------
// 4b, part 2: heat (gather). One thread per candidate cell. The CPU takes the max of
// 1 - d/heat_radius over every occupied voxel within reach; that falls as d grows, so the max is
// the value from the NEAREST occupied voxel. Each thread therefore scans its neighbourhood for
// the smallest squared offset, then evaluates the CPU's formula once, in double, the same way.
// The candidate count is only known on the GPU, so threads loop over the list (grid-stride).
// ---------------------------------------------------------------------------------------------
__global__ void heat_kernel(const int* cand_list, const unsigned int* cand_count, int heat_lo,
                            int heat_hi, int3 size, const unsigned char* occ_grid, double res,
                            double half_plus_inflation, double heat_radius, int* heat_idx,
                            float* heat_val, unsigned int* heat_count) {
    const unsigned int n = *cand_count;
    for (unsigned int t = blockIdx.x * blockDim.x + threadIdx.x; t < n;
         t += gridDim.x * blockDim.x) {
        const int i = cand_list[t];
        // An occupied voxel v reaches this cell if (cell - v) lies in [heat_lo, heat_hi] on every
        // axis, i.e. v = cell + o with o in [-heat_hi, -heat_lo].
        int best = INT_MAX;
        for (int dz = -heat_hi; dz <= -heat_lo; ++dz)
            for (int dy = -heat_hi; dy <= -heat_lo; ++dy) {
                const int row = i + size.x * (dy + size.y * dz);
                for (int dx = -heat_hi; dx <= -heat_lo; ++dx)
                    if (occ_grid[row + dx]) best = min(best, dx * dx + dy * dy + dz * dz);
            }
        if (best == INT_MAX) continue;          // nothing in reach

        // CPU: d = |centre(cell) - centre(v)| - (half + inflation). The offsets are multiples of
        // res, so the squared distance is exact and sqrt rounds the same as on the CPU.
        const double d = sqrt(best * res * res) - half_plus_inflation;
        if (d >= heat_radius) continue;
        const double h = fmax(0.0, fmin(1.0, 1.0 - d / heat_radius));
        const unsigned int slot = atomicAdd(heat_count, 1u);
        heat_idx[slot] = i;
        heat_val[slot] = static_cast<float>(h);
    }
}

SparseVoxelGrid::SparseVoxelGrid(double resolution, double inflation_radius)
    : voxel_resolution_(resolution), inflation_radius_(inflation_radius),
      kd_adaptor_(nullptr), kdtree_(nullptr), gpu_(std::make_unique<GpuBuffers>()) {}

SparseVoxelGrid::~SparseVoxelGrid() = default;
SparseVoxelGrid::SparseVoxelGrid(SparseVoxelGrid&&) noexcept = default;
SparseVoxelGrid& SparseVoxelGrid::operator=(SparseVoxelGrid&&) noexcept = default;

// Steps 4a + 4b on the GPU. Fills occupied_voxels_inflated_, continuous_inflated_bounds_ and
// heat_ from occupied_voxels_raw_, exactly as the CPU's rebuild_derived_from_occupied() does.
void SparseVoxelGrid::rebuild_on_gpu() {
    occupied_voxels_inflated_.clear();
    continuous_inflated_bounds_.clear();
    heat_.clear();
    if (occupied_voxels_raw_.empty()) return;   // a 0-block launch is an error
    if (!gpu_) gpu_ = std::make_unique<GpuBuffers>();   // e.g. after being moved from
    GpuBuffers& g = *gpu_;

    const double half = voxel_resolution_ / 2.0;
    const double hpi = half + inflation_radius_;
    const bool want_heat = heat_radius_ > 0.0;
    // The CPU's boxes are to_index(centre -/+ reach) around each voxel. Their offsets are the same
    // for every voxel, so take them once from voxel 0. With the defaults: inflation [-2, 2],
    // heat [-4, 4].
    const Eigen::Vector3d c0 = to_center(Eigen::Vector3i::Zero());
    const int box_lo = to_index(c0 - Eigen::Vector3d::Constant(hpi)).x();
    const int box_hi = to_index(c0 + Eigen::Vector3d::Constant(hpi)).x();
    const int side = box_hi - box_lo + 1;
    const double reach = hpi + heat_radius_;
    const int heat_lo = to_index(c0 - Eigen::Vector3d::Constant(reach)).x();
    const int heat_hi = to_index(c0 + Eigen::Vector3d::Constant(reach)).x();
    // A heat cell is at most (heat - inflation) beyond the inflation box, so that is the band.
    const int band_lo = heat_lo - box_lo, band_hi = heat_hi - box_hi;
    const int band_side = band_hi - band_lo + 1;
    // The dense box must hold every cell any kernel touches: heat candidates reach heat_hi from
    // a voxel, and the heat kernel reads heat_hi beyond a candidate.
    const int margin = want_heat ? 2 * std::max(heat_hi, -heat_lo) : std::max(box_hi, -box_lo);

    // --- pack occupied voxels + bounding box (one pass over the CPU set) ---
    COAST_PHASE_START(Compute, "4ab pack");
    constexpr int INF = std::numeric_limits<int>::max();
    constexpr int NEG_INF = std::numeric_limits<int>::lowest();
    int3 lo = make_int3(INF, INF, INF), hi = make_int3(NEG_INF, NEG_INF, NEG_INF);
    g.occ_list.clear();
    g.occ_list.reserve(occupied_voxels_raw_.size());
    for (const auto& v : occupied_voxels_raw_) {
        g.occ_list.push_back(make_int3(v.x(), v.y(), v.z()));
        lo.x = std::min(lo.x, v.x()); lo.y = std::min(lo.y, v.y()); lo.z = std::min(lo.z, v.z());
        hi.x = std::max(hi.x, v.x()); hi.y = std::max(hi.y, v.y()); hi.z = std::max(hi.z, v.z());
    }
    const int n_occ = static_cast<int>(g.occ_list.size());
    const int3 origin = make_int3(lo.x - margin, lo.y - margin, lo.z - margin);
    const int3 size = make_int3(hi.x - lo.x + 1 + 2 * margin,
                                hi.y - lo.y + 1 + 2 * margin,
                                hi.z - lo.z + 1 + 2 * margin);
    const size_t n_cells = static_cast<size_t>(size.x) * size.y * size.z;
    COAST_PHASE_STOP(Compute, "4ab pack");

    // --- copy in, clear ---
    COAST_PHASE_START(Copy, "4ab copy in + clear");
    g.reserve(n_occ, n_cells);
    CUDA_CHECK(cudaMemcpy(g.d_occ, g.occ_list.data(), n_occ * sizeof(int3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g.d_occ_grid, 0, n_cells * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemset(g.d_infl_flag, 0, n_cells * sizeof(unsigned int)));
    if (want_heat) CUDA_CHECK(cudaMemset(g.d_cand_flag, 0, n_cells * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(g.d_counts, 0, 3 * sizeof(unsigned int)));
    COAST_PHASE_STOP(Copy, "4ab copy in + clear");

    // --- 4a: one launch, n_occ blocks x side^3 threads ---
    COAST_PHASE_START(Compute, "4a inflate kernel");
    inflate_kernel<<<n_occ, dim3(side, side, side)>>>(g.d_occ, origin, size, box_lo, g.d_occ_grid,
                                                       g.d_infl_flag, g.d_infl_list, g.d_counts,
                                                       g.d_bounds, voxel_resolution_, half, hpi);
    CUDA_CHECK(cudaGetLastError());
    unsigned int n_infl = 0;   // needed on the host to size the band launch (also waits for 4a)
    CUDA_CHECK(cudaMemcpy(&n_infl, g.d_counts, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    COAST_PHASE_STOP(Compute, "4a inflate kernel");

    unsigned int counts[3] = {n_infl, 0, 0};
    if (want_heat) {
        // --- 4b part 1: narrow band of candidate cells ---
        COAST_PHASE_START(Compute, "4b band kernel");
        const long n_threads = static_cast<long>(n_infl) * band_side * band_side * band_side;
        const int block = 256;
        band_kernel<<<static_cast<unsigned int>((n_threads + block - 1) / block), block>>>(
            g.d_infl_list, static_cast<int>(n_infl), band_lo, band_side, size, g.d_infl_flag,
            g.d_cand_flag, g.d_cand_list, g.d_counts + 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        COAST_PHASE_STOP(Compute, "4b band kernel");

        // --- 4b part 2: heat, one thread per candidate (count read on the GPU) ---
        COAST_PHASE_START(Compute, "4b heat kernel");
        // Enough threads to fill the GPU once; each loops over candidates if there are more.
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        heat_kernel<<<sms * 6, 256>>>(g.d_cand_list, g.d_counts + 1, heat_lo, heat_hi, size,
                                      g.d_occ_grid, voxel_resolution_, hpi, heat_radius_,
                                      g.d_heat_idx, g.d_heat_val, g.d_counts + 2);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        COAST_PHASE_STOP(Compute, "4b heat kernel");
    }

    // --- copy out ---
    COAST_PHASE_START(Copy, "4ab copy out");
    CUDA_CHECK(cudaMemcpy(counts, g.d_counts, 3 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    g.infl_list.resize(counts[0]);
    g.bounds.resize(6 * static_cast<size_t>(n_occ));
    g.heat_idx.resize(counts[2]);
    g.heat_val.resize(counts[2]);
    CUDA_CHECK(cudaMemcpy(g.infl_list.data(), g.d_infl_list, counts[0] * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.bounds.data(), g.d_bounds, g.bounds.size() * sizeof(double), cudaMemcpyDeviceToHost));
    if (counts[2] > 0) {
        CUDA_CHECK(cudaMemcpy(g.heat_idx.data(), g.d_heat_idx, counts[2] * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g.heat_val.data(), g.d_heat_val, counts[2] * sizeof(float), cudaMemcpyDeviceToHost));
    }
    COAST_PHASE_STOP(Copy, "4ab copy out");

    // --- unpack into the structures the front end reads ---
    auto world = [&](int i) {
        return Eigen::Vector3i(origin.x + i % size.x, origin.y + (i / size.x) % size.y,
                               origin.z + i / (size.x * size.y));
    };
    COAST_PHASE_START(Compute, "4a unpack");
    occupied_voxels_inflated_.reserve(counts[0]);
    for (const int i : g.infl_list) occupied_voxels_inflated_.insert(world(i));
    continuous_inflated_bounds_.reserve(n_occ);   // same order as the CPU: iteration order of the set
    for (int k = 0; k < n_occ; ++k) {
        const double* b = &g.bounds[6 * k];
        continuous_inflated_bounds_.emplace_back(Eigen::Vector3d(b[0], b[1], b[2]),
                                                 Eigen::Vector3d(b[3], b[4], b[5]));
    }
    COAST_PHASE_STOP(Compute, "4a unpack");

    COAST_PHASE_START(Compute, "4b unpack");
    heat_.reserve(counts[2]);
    for (unsigned int k = 0; k < counts[2]; ++k) heat_.emplace(world(g.heat_idx[k]), g.heat_val[k]);
    COAST_PHASE_STOP(Compute, "4b unpack");
}

} // namespace gpu
} // namespace mapping
} // namespace trajectory_planner
