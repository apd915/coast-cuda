// libhtk-backed implementation of common/phase_timer.hpp. Built only with COAST_USE_HTK=ON.

#include "phase_timer.hpp"
#include "stats.hpp"

#include "htk.h"

#ifdef COAST_PHASE_CUDA_SYNC
#include <cuda_runtime.h>
#endif

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace coast_phase {
namespace {

htkTimerKind_t to_htk(Kind k) {
    switch (k) {
        case Kind::Compute: return htkTimerKind_Compute;
        case Kind::Copy:    return htkTimerKind_Copy;
        case Kind::GPU:     return htkTimerKind_GPU;
        case Kind::Generic: break;
    }
    return htkTimerKind_Generic;
}

const char* kind_name(htkTimerKind_t k) {
    switch (k) {
        case htkTimerKind_Compute: return "Compute";
        case htkTimerKind_Copy:    return "Copy";
        case htkTimerKind_GPU:     return "GPU";
        default:                   return "Generic";
    }
}

inline void sync() {
#ifdef COAST_PHASE_CUDA_SYNC
    cudaDeviceSynchronize();
#endif
}

struct Phase {
    std::string name;
    const char* kind;
    std::vector<double> ms;
};
std::vector<Phase> phases;          // in order of first appearance
std::vector<double> update_totals;  // update_from_scan per counted scan, from the bench timer
std::size_t scans_counted = 0;
std::size_t unstopped = 0;

Phase& phase(const std::string& name, const char* kind) {
    for (auto& p : phases)
        if (p.name == name) return p;
    phases.push_back({name, kind, {}});
    return phases.back();
}

}  // namespace

void init(int* argc, char*** argv) { htk_init(argc, argv); }

void start(Kind kind, const char* name, const char* file, const char* fun, int line) {
    sync();
    htkTimer_start(to_htk(kind), std::string(name), file, fun, line);
}

void stop(Kind kind, const char* name, const char* file, const char* fun, int line) {
    sync();
    htkTimer_stop(to_htk(kind), std::string(name), file, fun, line);
}

void after_scan(bool counted, double update_ms) {
    if (_timer == nullptr) return;
    for (htkTimerNode_t n = _timer->head; n != nullptr; n = htkTimerNode_getNext(n)) {
        if (!htkTimerNode_stoppedQ(n)) { ++unstopped; continue; }
        if (!counted) continue;
        const char* msg = htkTimerNode_getMessage(n);
        phase(msg ? msg : "(unnamed)", kind_name(htkTimerNode_getKind(n)))
            .ms.push_back(static_cast<double>(htkTimerNode_getElapsedTime(n)) * 1e-6);
    }
    if (counted) {
        update_totals.push_back(update_ms);
        ++scans_counted;
    }
    // Start the next scan with an empty list: htkTimer_start walks the whole list, so letting
    // it grow would make every later timer slower (and part of that walk is inside the timing).
    htkTimer_delete(_timer);
    _timer = htkTimer_new();
}

void report() {
    if (unstopped > 0) {
        std::printf("\nWARNING: %zu phase timer(s) were started but never stopped; check that "
                    "every COAST_PHASE_START has a matching COAST_PHASE_STOP.\n", unstopped);
    }
    if (phases.empty()) {
        std::printf("\nNo phase timers recorded (no COAST_PHASE_START/STOP in the GPU code?).\n");
        return;
    }
    std::printf("\nPer-phase times (libhtk), over %zu counted scans; mean/median/p95/max are over "
                "the scans in which the phase ran:\n", scans_counted);
    std::printf("  %-24s %-8s %6s %9s %9s %9s %9s %10s\n", "phase", "kind", "runs", "mean",
                "median", "p95", "max", "ms/scan");
    double per_scan_sum = 0.0;
    for (const auto& p : phases) {
        const auto s = common::stats(p.ms);
        double total = 0.0;
        for (double v : p.ms) total += v;
        const double per_scan = scans_counted ? total / scans_counted : 0.0;
        per_scan_sum += per_scan;
        std::printf("  %-24s %-8s %6zu %9.3f %9.3f %9.3f %9.3f %10.3f\n", p.name.c_str(), p.kind,
                    p.ms.size(), s.mean, s.median, s.p95, s.max, per_scan);
    }
    double upd = 0.0;
    for (double v : update_totals) upd += v;
    upd = update_totals.empty() ? 0.0 : upd / update_totals.size();
    std::printf("  %-24s %-8s %6s %9s %9s %9s %9s %10.3f\n", "sum of phases", "", "", "", "", "",
                "", per_scan_sum);
    std::printf("  %-24s %-8s %6s %9s %9s %9s %9s %10.3f\n", "update_from_scan (bench)", "", "",
                "", "", "", "", upd);
    std::printf("  %-24s %-8s %6s %9s %9s %9s %9s %10.3f\n", "outside any phase", "", "", "", "",
                "", "", upd - per_scan_sum);
    std::printf("  ms/scan = total time in the phase / counted scans, so a phase that does not "
                "run every scan (e.g. prune) adds its average share.\n");
}

}  // namespace coast_phase
