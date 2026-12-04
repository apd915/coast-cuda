#pragma once
// Per-phase timers for the GPU implementation, recorded with the course's libhtk
// (htkTimer_start / htkTimer_stop) and summarised by bench_gpu.
//
// Usage, in coast_gpu/src/voxel_grid_gpu.cu:
//
//     COAST_PHASE_START(Copy, "copy in");
//     cudaMemcpy(...);
//     COAST_PHASE_STOP(Copy, "copy in");
//
//     COAST_PHASE_START(Compute, "4b heat");
//     heat_kernel<<<grid, block>>>(...);
//     COAST_PHASE_STOP(Compute, "4b heat");
//
// The kind is one of htk's timer kinds: Compute, Copy, GPU, Generic. A START and its STOP must
// use the same kind and the same name, and every phase started in a scan must be stopped in it.
//
// Active only when built with -DCOAST_USE_HTK=ON (which defines COAST_HAVE_HTK); otherwise the
// macros expand to nothing and the code is exactly as if they were not there. Timers cost a
// few microseconds each, so take headline update_from_scan numbers from a build without them.
//
// When CUDA is available, START and STOP each call cudaDeviceSynchronize() before reading the
// clock, so a phase contains exactly the GPU work launched inside it: kernel launches return
// before the kernel has run, and without the sync a phase would time only the launch.

namespace coast_phase {

enum class Kind { Generic, Compute, Copy, GPU };

#ifdef COAST_HAVE_HTK

void start(Kind kind, const char* name, const char* file, const char* fun, int line);
void stop(Kind kind, const char* name, const char* file, const char* fun, int line);

// For the benchmark. init() once at startup. after_scan() after each scan's timed region:
// collects that scan's phase times (kept for the summary only if `counted`, i.e. past warm-up)
// and clears htk's timer list, so the list never grows and timer overhead stays constant.
// report() prints the per-phase summary.
void init(int* argc, char*** argv);
void after_scan(bool counted, double update_ms);
void report();
constexpr bool enabled = true;

#define COAST_PHASE_START(kind, name) \
    ::coast_phase::start(::coast_phase::Kind::kind, (name), __FILE__, __func__, __LINE__)
#define COAST_PHASE_STOP(kind, name) \
    ::coast_phase::stop(::coast_phase::Kind::kind, (name), __FILE__, __func__, __LINE__)

#else

inline void init(int*, char***) {}
inline void after_scan(bool, double) {}
inline void report() {}
constexpr bool enabled = false;

#define COAST_PHASE_START(kind, name) ((void)0)
#define COAST_PHASE_STOP(kind, name) ((void)0)

#endif

}  // namespace coast_phase
