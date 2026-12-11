#pragma once
// Per-phase timers for the map implementations in coast_gpu/ (GPU kernels and the instrumented
// CPU path), summarised by bench_gpu and voxelmap_live.
//
// Usage, in the map code:
//
//     COAST_PHASE_START(Copy, "4ab copy in");
//     cudaMemcpy(...);
//     COAST_PHASE_STOP(Copy, "4ab copy in");
//
// The kind is one of htk's timer kinds: Compute, Copy, GPU, Generic. A START and its STOP use the
// same kind and name, and every phase started in a scan is stopped in it. Names start with the
// step they belong to ("1 raycast", "4a inflation", "4b heat kernel", "4c kd-tree", ...); the
// comparison table groups rows by that prefix.
//
// Off by default: until set_enabled(true), each macro costs one branch, so headline numbers can
// be taken from the same binary. When on, times come from std::chrono::steady_clock; in a build
// with -DCOAST_USE_HTK=ON every phase is also recorded through libhtk (htkTimer_start/stop).
//
// Once GPU code has run (enable_gpu_sync()), START and STOP call cudaDeviceSynchronize() before
// reading the clock, so a phase contains exactly the GPU work launched inside it. A process that
// never uses the GPU never makes a CUDA call from here.
//
// Results are kept per "lane" (set_lane("GPU"), set_lane("CPU")), so one process can time several
// implementations and report_comparison() can put them side by side.

#include <string>

namespace coast_phase {

enum class Kind { Generic, Compute, Copy, GPU };

extern bool g_enabled;
inline bool enabled() { return g_enabled; }
void set_enabled(bool on);
void enable_gpu_sync();

void start(Kind kind, const char* name, const char* file, const char* fun, int line);
void stop(Kind kind, const char* name, const char* file, const char* fun, int line);

void init(int* argc, char*** argv);       // libhtk's htk_init in htk builds; otherwise nothing
void set_lane(const std::string& lane);   // where the following phases are recorded
// After each scan, outside the timed region: files this scan's phases under the current lane
// (kept for the summary only if `counted`, i.e. past warm-up) and resets per-scan state.
void after_scan(bool counted, double update_ms);
void report();              // per-phase table of each lane, one after the other

// Mean ms per scan of one lane since the previous call (all scans, warm-up included), grouped by
// step; resets that lane's window. For live displays.
struct Breakdown {
    double raycast = 0, mark = 0, prune = 0, infl_heat = 0, kd = 0, other = 0, total = 0;
    int scans = 0;
};
Breakdown take_window(const std::string& lane);
void report_comparison();   // all lanes side by side, grouped by step, with speedups

}  // namespace coast_phase

#define COAST_PHASE_START(kind, name)                                                         \
    do {                                                                                      \
        if (::coast_phase::enabled())                                                         \
            ::coast_phase::start(::coast_phase::Kind::kind, (name), __FILE__, __func__,       \
                                 __LINE__);                                                   \
    } while (0)
#define COAST_PHASE_STOP(kind, name)                                                          \
    do {                                                                                      \
        if (::coast_phase::enabled())                                                         \
            ::coast_phase::stop(::coast_phase::Kind::kind, (name), __FILE__, __func__,        \
                                __LINE__);                                                    \
    } while (0)
