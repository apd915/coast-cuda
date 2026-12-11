// Implementation of common/phase_timer.hpp.

#include "phase_timer.hpp"
#include "stats.hpp"

#ifdef COAST_PHASE_USE_HTK
#include "htk.h"
#endif
#ifdef COAST_PHASE_CUDA_SYNC
#include <cuda_runtime.h>
#endif

#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace coast_phase {

bool g_enabled = false;

namespace {

using Clock = std::chrono::steady_clock;

bool gpu_sync = false;

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Compute: return "Compute";
        case Kind::Copy:    return "Copy";
        case Kind::GPU:     return "GPU";
        case Kind::Generic: break;
    }
    return "Generic";
}

struct Open { std::string name; Kind kind; Clock::time_point t0; };
struct Record { std::string name; Kind kind; double ms; };
struct Phase { std::string name; Kind kind; std::vector<double> ms; };
struct Lane {
    std::string name;
    std::vector<Phase> phases;          // in order of first appearance
    std::vector<double> totals;         // update_from_scan per counted scan
    std::size_t scans = 0;
    Breakdown window;                   // running sums since the last take_window()
    Phase& phase(const std::string& n, Kind k) {
        for (auto& p : phases)
            if (p.name == n) return p;
        phases.push_back({n, k, {}});
        return phases.back();
    }
};

std::vector<Open> open_phases;
std::vector<Record> scan_records;
std::vector<Lane> lanes;
std::size_t current = 0;
std::size_t unstopped = 0;

Lane& lane() {
    if (lanes.empty()) lanes.push_back({"GPU", {}, {}, 0});
    return lanes[current];
}

inline void sync() {
#ifdef COAST_PHASE_CUDA_SYNC
    if (gpu_sync) cudaDeviceSynchronize();
#endif
}

#ifdef COAST_PHASE_USE_HTK
htkTimerKind_t to_htk(Kind k) {
    switch (k) {
        case Kind::Compute: return htkTimerKind_Compute;
        case Kind::Copy:    return htkTimerKind_Copy;
        case Kind::GPU:     return htkTimerKind_GPU;
        case Kind::Generic: break;
    }
    return htkTimerKind_Generic;
}
#endif

double total_ms(const Phase& p) {
    double t = 0.0;
    for (double v : p.ms) t += v;
    return t;
}

double per_scan(const Phase& p, const Lane& l) { return l.scans ? total_ms(p) / l.scans : 0.0; }

double mean(const std::vector<double>& v) {
    double t = 0.0;
    for (double x : v) t += x;
    return v.empty() ? 0.0 : t / v.size();
}

// "4b heat kernel" -> "4b"
std::string step_of(const std::string& name) { return name.substr(0, name.find(' ')); }

// Rows of the comparison: each step on its own, inflation + heat together (the GPU splits them
// into more phases than the CPU, so only their sum compares like for like).
struct Group { const char* label; std::vector<std::string> steps; };
const std::vector<Group> kGroups = {
    {"1 raycast", {"1"}},
    {"2 mark returns", {"2"}},
    {"3 prune", {"3"}},
    {"4a+4b inflation + heat", {"4a", "4b", "4ab"}},
    {"4c kd-tree", {"4c"}},
};

bool in_group(const Group& g, const std::string& phase_name) {
    const std::string s = step_of(phase_name);
    for (const auto& x : g.steps)
        if (x == s) return true;
    return false;
}

}  // namespace

void set_enabled(bool on) { g_enabled = on; }
void enable_gpu_sync() { gpu_sync = true; }

void init(int* argc, char*** argv) {
#ifdef COAST_PHASE_USE_HTK
    htk_init(argc, argv);
#else
    (void)argc;
    (void)argv;
#endif
}

void set_lane(const std::string& name) {
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (lanes[i].name == name) { current = i; return; }
    lanes.push_back({name, {}, {}, 0});
    current = lanes.size() - 1;
}

void start(Kind kind, const char* name, const char* file, const char* fun, int line) {
    sync();
#ifdef COAST_PHASE_USE_HTK
    htkTimer_start(to_htk(kind), std::string(name), file, fun, line);
#else
    (void)file; (void)fun; (void)line;
#endif
    open_phases.push_back({name, kind, Clock::now()});
}

void stop(Kind kind, const char* name, const char* file, const char* fun, int line) {
    sync();
    const auto t1 = Clock::now();
#ifdef COAST_PHASE_USE_HTK
    htkTimer_stop(to_htk(kind), std::string(name), file, fun, line);
#else
    (void)file; (void)fun; (void)line;
#endif
    for (std::size_t i = open_phases.size(); i-- > 0;) {
        if (open_phases[i].name == name) {
            scan_records.push_back({name, open_phases[i].kind,
                                    std::chrono::duration<double, std::milli>(t1 - open_phases[i].t0).count()});
            open_phases.erase(open_phases.begin() + static_cast<long>(i));
            return;
        }
    }
    (void)kind;
}

void after_scan(bool counted, double update_ms) {
    if (!g_enabled) return;
    unstopped += open_phases.size();
    open_phases.clear();
    {   // live window (every scan)
        Breakdown& w = lane().window;
        for (const auto& r : scan_records) {
            const std::string step = r.name.substr(0, r.name.find(' '));
            if (step == "1") w.raycast += r.ms;
            else if (step == "2") w.mark += r.ms;
            else if (step == "3") w.prune += r.ms;
            else if (step == "4c") w.kd += r.ms;
            else if (step == "4a" || step == "4b" || step == "4ab") w.infl_heat += r.ms;
        }
        w.total += update_ms;
        ++w.scans;
    }
    if (counted) {
        Lane& l = lane();
        for (const auto& r : scan_records) l.phase(r.name, r.kind).ms.push_back(r.ms);
        l.totals.push_back(update_ms);
        ++l.scans;
    }
    scan_records.clear();
#ifdef COAST_PHASE_USE_HTK
    // libhtk's start walks its whole list; clearing it every scan keeps that walk short.
    if (_timer != nullptr) {
        htkTimer_delete(_timer);
        _timer = htkTimer_new();
    }
#endif
}

Breakdown take_window(const std::string& name) {
    for (auto& l : lanes) {
        if (l.name != name) continue;
        Breakdown b = l.window;
        l.window = Breakdown{};
        if (b.scans > 0) {
            const double n = b.scans;
            b.raycast /= n; b.mark /= n; b.prune /= n; b.infl_heat /= n; b.kd /= n; b.total /= n;
            b.other = b.total - (b.raycast + b.mark + b.prune + b.infl_heat + b.kd);
        }
        return b;
    }
    return Breakdown{};
}

void report() {
    if (!g_enabled) return;
    if (unstopped > 0)
        std::printf("\nWARNING: %zu phase timer(s) were started but never stopped.\n", unstopped);
    for (const auto& l : lanes) {
        if (l.scans == 0) continue;
        std::printf("\n[%s] per-phase times over %zu counted scans (mean/median/p95/max over the "
                    "scans in which the phase ran):\n", l.name.c_str(), l.scans);
        std::printf("  %-24s %-8s %6s %9s %9s %9s %9s %10s\n", "phase", "kind", "runs", "mean",
                    "median", "p95", "max", "ms/scan");
        double sum = 0.0;
        for (const auto& p : l.phases) {
            const auto s = common::stats(p.ms);
            sum += per_scan(p, l);
            std::printf("  %-24s %-8s %6zu %9.3f %9.3f %9.3f %9.3f %10.3f\n", p.name.c_str(),
                        kind_name(p.kind), p.ms.size(), s.mean, s.median, s.p95, s.max,
                        per_scan(p, l));
        }
        const double upd = mean(l.totals);
        std::printf("  %-24s %58.3f\n", "sum of phases", sum);
        std::printf("  %-24s %58.3f\n", "update_from_scan", upd);
        std::printf("  %-24s %58.3f\n", "outside any phase", upd - sum);
    }
    std::fflush(stdout);
}

void report_comparison() {
    if (!g_enabled) return;
    std::vector<const Lane*> ls;
    for (const auto& l : lanes)
        if (l.scans > 0) ls.push_back(&l);
    if (ls.empty()) return;
    int ci = -1, gi = -1;   // columns of the CPU and GPU lanes, for the speedup column
    for (std::size_t i = 0; i < ls.size(); ++i) {
        if (ls[i]->name == "CPU") ci = static_cast<int>(i);
        if (ls[i]->name == "GPU") gi = static_cast<int>(i);
    }
    const bool speedup = ci >= 0 && gi >= 0;

    std::printf("\n=== Per-phase times, ms per scan (mean) ===\n");
    std::printf("  %-28s", "phase");
    for (const auto* l : ls) std::printf(" %10s", l->name.c_str());
    if (speedup) std::printf(" %9s", "speedup");
    std::printf("\n");

    auto group_ms = [](const Lane& l, const Group& g) {
        double t = 0.0;
        for (const auto& p : l.phases)
            if (in_group(g, p.name)) t += per_scan(p, l);
        return t;
    };
    auto row = [&](const std::string& label, const std::vector<double>& v, bool show_speedup) {
        std::printf("  %-28s", label.c_str());
        for (double x : v) {
            if (x < 0) std::printf(" %10s", "-");
            else std::printf(" %10.3f", x);
        }
        if (speedup && show_speedup) {
            const double c = v[ci], g = v[gi];
            if (c > 0 && g > 0) std::printf(" %8.1fx", c / g);
        }
        std::printf("\n");
    };

    double sums[8] = {0};
    for (const auto& g : kGroups) {
        std::vector<double> v;
        bool any = false;
        for (std::size_t i = 0; i < ls.size(); ++i) {
            const double t = group_ms(*ls[i], g);
            sums[i] += t;
            v.push_back(t);
            for (const auto& p : ls[i]->phases) any |= in_group(g, p.name);
        }
        if (!any) continue;
        row(g.label, v, true);
        // Detail rows: the individual phases inside a group of several.
        if (g.steps.size() > 1) {
            for (std::size_t i = 0; i < ls.size(); ++i)
                for (const auto& p : ls[i]->phases) {
                    if (!in_group(g, p.name)) continue;
                    std::vector<double> d(ls.size(), -1.0);
                    d[i] = per_scan(p, *ls[i]);
                    row("    " + p.name + " (" + ls[i]->name + ")", d, false);
                }
        }
    }
    std::vector<double> outside, totals;
    for (std::size_t i = 0; i < ls.size(); ++i) {
        const double upd = mean(ls[i]->totals);
        totals.push_back(upd);
        outside.push_back(upd - sums[i]);
    }
    row("other (outside any phase)", outside, false);
    row("update_from_scan total", totals, true);
    std::printf("  over");
    for (const auto* l : ls) std::printf(" %zu %s", l->scans, l->name.c_str());
    std::printf(" scans; timers add a little overhead, take headline numbers with them off\n");
    std::fflush(stdout);
}

}  // namespace coast_phase
