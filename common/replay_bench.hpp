#pragma once
// The replay benchmark, shared by bench_cpu and bench_gpu so both implementations are timed by
// exactly the same code: same scans, same options, same clock, same statistics, same map dump.
//
// Grid is any class with SparseVoxelGrid's constructor, setters, update_from_scan() and getters.
// Each scan is timed from the call to update_from_scan() until it returns, so everything the
// implementation does per scan (including any copies and synchronisation) is inside the timing.
//
//   bench_xxx scans.cvms [--res M] [--inflation M] [--heat M] [--window M] [--thickness M]
//             [--warmup N] [--repeat N] [--frontier] [--csv FILE] [--dump-dir DIR]

#include "grid_config.hpp"
#include "scan_io.hpp"
#include "stats.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace common {

namespace replay_detail {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string scans_path;
    GridConfig grid;
    int warmup = 10;
    int repeat = 1;
    bool frontier = false;
    std::string csv, dump_dir;
};

[[noreturn]] inline void usage(const char* argv0, int code) {
    std::cout <<
        "usage: " << argv0 << " SCANS.cvms [options]\n"
        "map (defaults match minimum_snap_manager):\n"
        "  --res M         voxel resolution (0.5)\n"
        "  --inflation M   inflation radius (0.79)\n"
        "  --heat M        heat radius, <=0 disables (1.0)\n"
        "  --window M      rolling map window radius (15)\n"
        "  --thickness M   occupancy thickness (0)\n"
        "run:\n"
        "  --warmup N      scans excluded from the statistics (10)\n"
        "  --repeat N      replay the whole sequence N times on fresh grids (1)\n"
        "  --frontier      also time get_unknown_frontier()\n"
        "output:\n"
        "  --csv FILE      per-scan timings (last repeat)\n"
        "  --dump-dir DIR  write the final map as sorted cell lists\n";
    std::exit(code);
}

inline Options parse(int argc, char** argv) {
    Options o;
    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) usage(argv[0], 2);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") usage(argv[0], 0);
        else if (a == "--res") o.grid.resolution = std::atof(need(i));
        else if (a == "--inflation") o.grid.inflation = std::atof(need(i));
        else if (a == "--heat") o.grid.heat_radius = std::atof(need(i));
        else if (a == "--window") o.grid.window = std::atof(need(i));
        else if (a == "--thickness") o.grid.thickness = std::atof(need(i));
        else if (a == "--warmup") o.warmup = std::atoi(need(i));
        else if (a == "--repeat") o.repeat = std::max(1, std::atoi(need(i)));
        else if (a == "--frontier") o.frontier = true;
        else if (a == "--csv") o.csv = need(i);
        else if (a == "--dump-dir") o.dump_dir = need(i);
        else if (!a.empty() && a[0] != '-' && o.scans_path.empty()) o.scans_path = a;
        else { std::cerr << "unknown option " << a << "\n"; usage(argv[0], 2); }
    }
    if (o.scans_path.empty()) usage(argv[0], 2);
    return o;
}

template <class Cells>
void dump_cells(const std::filesystem::path& p, const Cells& cells) {
    std::vector<Eigen::Vector3i> v(cells.begin(), cells.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        return std::make_tuple(a.x(), a.y(), a.z()) < std::make_tuple(b.x(), b.y(), b.z());
    });
    std::ofstream f(p);
    for (const auto& c : v) f << c.x() << ' ' << c.y() << ' ' << c.z() << '\n';
}

template <class Grid>
void dump_map(const std::string& dir, const Grid& g) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    dump_cells(fs::path(dir) / "free.txt", g.get_free());
    dump_cells(fs::path(dir) / "occupied_raw.txt", g.get_occupied_raw());
    dump_cells(fs::path(dir) / "occupied_inflated.txt", g.get_occupied_inflated());

    std::vector<std::pair<Eigen::Vector3i, float>> heat(g.get_heat().begin(), g.get_heat().end());
    std::sort(heat.begin(), heat.end(), [](const auto& a, const auto& b) {
        return std::make_tuple(a.first.x(), a.first.y(), a.first.z()) <
               std::make_tuple(b.first.x(), b.first.y(), b.first.z());
    });
    std::ofstream f(fs::path(dir) / "heat.txt");
    f << std::setprecision(6);
    for (const auto& [c, h] : heat) f << c.x() << ' ' << c.y() << ' ' << c.z() << ' ' << h << '\n';
}

}  // namespace replay_detail

// Called after every scan, outside the timed region: after_scan(scan index, counted, update_ms).
// `counted` is false for warm-up scans. The default does nothing.
struct NoScanHook {
    void operator()(std::size_t, bool, double) const {}
};

// Called on every freshly built grid, before its first scan: configure(grid). The default does
// nothing; bench_gpu uses it to set the memory mode.
struct NoConfigure {
    template <class G> void operator()(G&) const {}
};

// Runs the whole benchmark for one implementation. `name` labels the output ("CPU", "GPU").
template <class Grid, class AfterScan = NoScanHook, class Configure = NoConfigure>
int replay_main(int argc, char** argv, const char* name, AfterScan after_scan = {},
                Configure configure = {}) {
    using namespace replay_detail;
    const Options o = parse(argc, argv);

    const std::vector<Scan> scans = load_scans(o.scans_path);
    if (scans.empty()) {
        std::cerr << o.scans_path << " contains no scans\n";
        return 1;
    }
    std::size_t total_pts = 0;
    for (const auto& s : scans) total_pts += s.hits.size();
    const double avg_pts = static_cast<double>(total_pts) / scans.size();
    std::cout << "[" << name << "] Loaded " << scans.size() << " scans from " << o.scans_path
              << ", " << static_cast<std::size_t>(avg_pts) << " points/scan avg\n";

    std::ofstream csv;
    std::vector<double> update_ms, frontier_ms;
    std::optional<Grid> grid;

    for (int rep = 0; rep < o.repeat; ++rep) {
        grid.emplace(make_grid<Grid>(o.grid));
        configure(*grid);
        const bool last = rep == o.repeat - 1;
        if (last && !o.csv.empty()) {
            csv.open(o.csv);
            csv << "scan,points,update_ms,frontier_ms,free,occupied_raw,occupied_inflated,heat\n";
        }
        for (std::size_t k = 0; k < scans.size(); ++k) {
            const auto t0 = Clock::now();
            grid->update_from_scan(scans[k].origin, scans[k].hits);
            const double u_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            double f_ms = 0.0;
            if (o.frontier) {
                const auto f0 = Clock::now();
                volatile std::size_t n = grid->get_unknown_frontier().size();
                (void)n;
                f_ms = std::chrono::duration<double, std::milli>(Clock::now() - f0).count();
            }
            const bool counted = static_cast<int>(k) >= o.warmup;
            if (counted) {
                update_ms.push_back(u_ms);
                frontier_ms.push_back(f_ms);
            }
            after_scan(k, counted, u_ms);
            if (csv.is_open()) {
                csv << k << ',' << scans[k].hits.size() << ',' << u_ms << ',' << f_ms << ','
                    << grid->num_free() << ',' << grid->num_raw() << ',' << grid->num_inflated()
                    << ',' << grid->get_heat().size() << '\n';
            }
        }
    }

    if (update_ms.empty()) {
        std::cerr << "No scans past the " << o.warmup << " warm-up scans; lower --warmup.\n";
        return 1;
    }
    const auto u = stats(update_ms);
    std::cout << std::fixed << std::setprecision(3)
              << "\n[" << name << "] update_from_scan over " << update_ms.size() << " scans ("
              << o.repeat << " pass(es), first " << o.warmup << " of each excluded):\n"
              << "  mean " << u.mean << " ms   median " << u.median << " ms   p95 " << u.p95
              << " ms   max " << u.max << " ms\n"
              << "  throughput " << std::setprecision(2) << avg_pts / (u.mean * 1e-3) / 1e6
              << " M points/s\n";
    if (o.frontier) {
        const auto f = stats(frontier_ms);
        std::cout << std::setprecision(3) << "get_unknown_frontier:\n  mean " << f.mean
                  << " ms   median " << f.median << " ms   p95 " << f.p95 << " ms\n";
    }
    std::cout << "Final map: " << grid->num_free() << " free, " << grid->num_raw()
              << " occupied, " << grid->num_inflated() << " inflated, "
              << grid->get_heat().size() << " heat cells\n";

    if (!o.dump_dir.empty()) {
        dump_map(o.dump_dir, *grid);
        std::cout << "Map written to " << o.dump_dir << "\n";
    }
    return 0;
}

}  // namespace common
