// Live voxel map: Livox Mid-360 -> COAST's SparseVoxelGrid (GPU and/or CPU), timed per scan,
// optionally published for RViz.
//
// Per incoming scan (the LiDAR's 10 Hz, as on the vehicle) this does what COAST does, in one
// process:
//   1. Preprocess, as roscopter's lidar_preprocessor does: drop non-finite points and points
//      outside [min_range, max_range], convert sensor FLU -> body FRD -> world NED, and
//      optionally keep one point per downsample_voxel cell.
//   2. Apply the scan to the map, as minimum_snap_manager::lidar_cb does:
//      grid.update_from_scan(sensor_origin, hits), once per enabled implementation ("lane"):
//      gpu (default) and/or cpu. Each lane is timed separately on the same scan; with both on,
//      their order alternates every scan.
//
// Parameters (see the README for the full table):
//   gpu, cpu          which implementations run (default: gpu only)
//   memory_mode       GPU memory mode: explicit | zerocopy | managed
//   publish           publish the map + a timing label for RViz (topics under /voxelmap;
//                     voxelmap/inflated is the halo only: inflated cells minus occupied ones)
//   publish_rate      Hz, outside the timed region
//   phase_table       time each phase and print a CPU-vs-GPU table on exit (CPU lane = the
//                     instrumented copy of coast_cpu's code in coast_gpu, run in CPU mode)
//
// The sensor pose is STATIC (parameters), for a LiDAR sitting on the bench. On the vehicle,
// lidar_preprocessor takes the pose from the state estimate instead.
//
// With record_path set, every processed scan (origin + NED hits, i.e. exactly what
// update_from_scan received) is written to a .cvms file, so bench_cpu and bench_gpu can replay
// the same live data.

#include "grid_config.hpp"
#include "scan_io.hpp"
#include "stats.hpp"
#ifdef COAST_HAVE_GPU
#include "phase_timer.hpp"
#include "voxel_grid_gpu.hpp"
#endif

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;
using PointCloud2 = sensor_msgs::msg::PointCloud2;

namespace {
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Cloud of voxel centres (NED, metres), with an optional intensity channel.
void start_cloud(PointCloud2& msg, std::size_t n, bool with_intensity) {
    sensor_msgs::PointCloud2Modifier mod(msg);
    if (with_intensity) {
        mod.setPointCloud2Fields(4, "x", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "z", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "intensity", 1, sensor_msgs::msg::PointField::FLOAT32);
    } else {
        mod.setPointCloud2FieldsByString(1, "xyz");
    }
    mod.resize(n);
}

template <class Cells>
void fill_cells(PointCloud2& msg, const Cells& cells, double res) {
    start_cloud(msg, cells.size(), false);
    sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
    for (const auto& c : cells) {
        *x = static_cast<float>(c.x() * res + res / 2); ++x;
        *y = static_cast<float>(c.y() * res + res / 2); ++y;
        *z = static_cast<float>(c.z() * res + res / 2); ++z;
    }
}

// Cells of `cells` that are not in `skip` (e.g. the inflated halo without the occupied voxels it
// contains, so a solid halo does not hide or z-fight with them).
template <class Cells, class Skip>
void fill_cells_except(PointCloud2& msg, const Cells& cells, const Skip& skip, double res) {
    std::size_t n = 0;
    for (const auto& c : cells) n += !skip.count(c);
    start_cloud(msg, n, false);
    sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
    for (const auto& c : cells) {
        if (skip.count(c)) continue;
        *x = static_cast<float>(c.x() * res + res / 2); ++x;
        *y = static_cast<float>(c.y() * res + res / 2); ++y;
        *z = static_cast<float>(c.z() * res + res / 2); ++z;
    }
}

template <class Heat>
void fill_heat(PointCloud2& msg, const Heat& heat, double res) {
    start_cloud(msg, heat.size(), true);
    sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z"), h(msg, "intensity");
    for (const auto& [c, v] : heat) {
        *x = static_cast<float>(c.x() * res + res / 2); ++x;
        *y = static_cast<float>(c.y() * res + res / 2); ++y;
        *z = static_cast<float>(c.z() * res + res / 2); ++z;
        *h = v; ++h;
    }
}

// One map implementation processing every scan, with its own timings.
struct Lane {
    virtual ~Lane() = default;
    virtual void update(const Eigen::Vector3d& origin, const std::vector<Eigen::Vector3d>& hits) = 0;
    virtual double time_frontier() = 0;   // ms
    virtual std::size_t num_free() const = 0;
    virtual std::size_t num_raw() const = 0;
    virtual std::size_t num_inflated() const = 0;
    virtual std::size_t num_heat() const = 0;
    virtual void fill(PointCloud2& occupied, PointCloud2& inflated, PointCloud2& heat,
                      double res) const = 0;

    std::string name;
    std::string breakdown;                 // last live per-phase line (phase_table:=true)
    std::vector<double> upd_ms, fr_ms;     // counted scans (past warm-up)
    double win_ms = 0.0;                   // rolling window for live reports
    int win_n = 0;
    double last_window_mean = 0.0;
};

template <class Grid>
struct LaneImpl : Lane {
    explicit LaneImpl(Grid g) : grid(std::move(g)) {}
    void update(const Eigen::Vector3d& o, const std::vector<Eigen::Vector3d>& h) override {
        grid.update_from_scan(o, h);
    }
    double time_frontier() override {
        const auto t0 = Clock::now();
        volatile std::size_t n = grid.get_unknown_frontier().size();
        (void)n;
        return ms_since(t0);
    }
    std::size_t num_free() const override { return grid.num_free(); }
    std::size_t num_raw() const override { return grid.num_raw(); }
    std::size_t num_inflated() const override { return grid.num_inflated(); }
    std::size_t num_heat() const override { return grid.get_heat().size(); }
    void fill(PointCloud2& occ, PointCloud2& infl, PointCloud2& heat, double res) const override {
        fill_cells(occ, grid.get_occupied_raw(), res);
        fill_cells_except(infl, grid.get_occupied_inflated(), grid.get_occupied_raw(), res);
        fill_heat(heat, grid.get_heat(), res);
    }
    Grid grid;
};
}  // namespace

class VoxelMapLive : public rclcpp::Node {
public:
    VoxelMapLive() : Node("voxelmap_live") {
        // Which implementations run on each scan.
        declare_parameter("gpu", true);
        declare_parameter("cpu", false);
        declare_parameter("memory_mode", "explicit");   // GPU: explicit | zerocopy | managed
        // Time every phase (raycast, inflation, heat, KD-tree, ...) and print a CPU-vs-GPU table
        // on exit. Timers add a little overhead; leave off for headline numbers.
        declare_parameter("phase_table", false);
        // Visualisation (outside the timed region).
        declare_parameter("publish", false);
        declare_parameter("publish_rate", 2.0);         // Hz
        declare_parameter("publish_source", "");        // gpu | cpu; empty = gpu if running
        declare_parameter("map_frame", "ned");          // frame of the published clouds
        declare_parameter("label_frame", "map");        // frame of the timing label
        // Input and preprocessing (lidar_preprocessor's parameters and defaults).
        declare_parameter("input_topic", "/livox/lidar");
        // Scans queued while one is processed. Keep 10 for recording (no scan dropped while the
        // map keeps up); use 1-2 when a scan can take longer than the LiDAR period, so the map
        // skips stale scans instead of falling further behind.
        declare_parameter("queue_depth", 10);
        declare_parameter("min_range", 0.1);          // m; Mid-360 blind zone
        declare_parameter("max_range", 0.0);          // m; 0 = keep every return
        declare_parameter("downsample_voxel", 0.0);   // m; 0 = disabled
        // Static sensor pose: position in NED, and body (FRD) attitude as roll/pitch/yaw.
        declare_parameter("sensor_position_ned", std::vector<double>{0.0, 0.0, 0.0});
        declare_parameter("sensor_rpy_deg", std::vector<double>{0.0, 0.0, 0.0});
        // Map (see common/grid_config.hpp).
        common::GridConfig g;
        declare_parameter("voxel_resolution", g.resolution);
        declare_parameter("inflation_radius", g.inflation);
        declare_parameter("heat_radius", g.heat_radius);
        declare_parameter("map_window_radius", g.window);
        declare_parameter("occupancy_thickness", g.thickness);
        // Run control and output.
        declare_parameter("warmup_scans", 10);      // excluded from the final statistics
        declare_parameter("max_scans", 0);          // stop after this many; 0 = until Ctrl-C
        declare_parameter("report_every", 10);      // scans between live log lines (10 = 1 s)
        declare_parameter("time_frontier", false);  // also time get_unknown_frontier()
        declare_parameter("record_path", "");       // .cvms file of processed scans
        declare_parameter("csv_path", "");          // per-scan timings

        min_range_ = get_parameter("min_range").as_double();
        max_range_ = get_parameter("max_range").as_double();
        downsample_ = get_parameter("downsample_voxel").as_double();
        g.resolution = get_parameter("voxel_resolution").as_double();
        g.inflation = get_parameter("inflation_radius").as_double();
        g.heat_radius = get_parameter("heat_radius").as_double();
        g.window = get_parameter("map_window_radius").as_double();
        g.thickness = get_parameter("occupancy_thickness").as_double();
        res_ = g.resolution;
        warmup_ = get_parameter("warmup_scans").as_int();
        max_scans_ = get_parameter("max_scans").as_int();
        report_every_ = std::max<int64_t>(1, get_parameter("report_every").as_int());
        time_frontier_ = get_parameter("time_frontier").as_bool();

        origin_ = vec3("sensor_position_ned");
        const Eigen::Vector3d rpy = vec3("sensor_rpy_deg") * M_PI / 180.0;
        R_ned_body_ = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                       Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                       Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();

        // ---- lanes ----
#ifdef COAST_HAVE_GPU
        coast_phase::set_enabled(get_parameter("phase_table").as_bool());
#endif
        if (get_parameter("gpu").as_bool()) {
#ifdef COAST_HAVE_GPU
            using GpuGrid = trajectory_planner::mapping::gpu::SparseVoxelGrid;
            trajectory_planner::mapping::gpu::MemoryMode mode{};
            const auto m = get_parameter("memory_mode").as_string();
            if (!trajectory_planner::mapping::gpu::parse_memory_mode(m, mode))
                throw std::runtime_error("memory_mode must be explicit, zerocopy or managed, not " + m);
            auto lane = std::make_unique<LaneImpl<GpuGrid>>(common::make_grid<GpuGrid>(g));
            lane->grid.set_memory_mode(mode);
            lane->name = "GPU";
            RCLCPP_INFO(get_logger(), "GPU lane: %s, memory mode %s",
                        trajectory_planner::mapping::gpu::gpu_device_summary().c_str(), m.c_str());
            lanes_.push_back(std::move(lane));
#else
            throw std::runtime_error("gpu:=true but voxelmap_live was built without CUDA "
                                     "(use gpu:=false cpu:=true)");
#endif
        }
        if (get_parameter("cpu").as_bool()) {
#ifdef COAST_HAVE_GPU
            // The instrumented copy in CPU mode: coast_cpu's code (bit-identical results) with
            // phase timers; it never touches the GPU.
            using CpuGrid = trajectory_planner::mapping::gpu::SparseVoxelGrid;
            auto lane = std::make_unique<LaneImpl<CpuGrid>>(common::make_grid<CpuGrid>(g));
            lane->grid.set_use_gpu(false);
#else
            using CpuGrid = trajectory_planner::mapping::SparseVoxelGrid;
            auto lane = std::make_unique<LaneImpl<CpuGrid>>(common::make_grid<CpuGrid>(g));
#endif
            lane->name = "CPU";
            lanes_.push_back(std::move(lane));
        }
        if (lanes_.empty()) throw std::runtime_error("nothing to run: set gpu:=true and/or cpu:=true");

        // ---- outputs ----
        if (const auto p = get_parameter("record_path").as_string(); !p.empty()) {
            writer_ = std::make_unique<common::ScanWriter>(p);
        }
        if (const auto p = get_parameter("csv_path").as_string(); !p.empty()) {
            csv_.open(p);
            csv_ << "scan,points_in,points_out,preprocess_ms";
            for (const auto& l : lanes_) csv_ << ',' << l->name << "_update_ms," << l->name << "_frontier_ms";
            csv_ << ",free,occupied_raw,occupied_inflated,heat\n";
        }
        if (get_parameter("publish").as_bool()) {
            const auto src = get_parameter("publish_source").as_string();
            publish_lane_ = lanes_.front().get();
            for (const auto& l : lanes_)
                if (!src.empty() && (src == "gpu" ? "GPU" : src == "cpu" ? "CPU" : "") == l->name)
                    publish_lane_ = l.get();
            map_frame_ = get_parameter("map_frame").as_string();
            label_frame_ = get_parameter("label_frame").as_string();
            pub_occ_ = create_publisher<PointCloud2>("voxelmap/occupied", 2);
            pub_infl_ = create_publisher<PointCloud2>("voxelmap/inflated", 2);
            pub_heat_ = create_publisher<PointCloud2>("voxelmap/heat", 2);
            pub_hits_ = create_publisher<PointCloud2>("voxelmap/hits", 2);
            pub_label_ = create_publisher<visualization_msgs::msg::Marker>("voxelmap/timing", 2);
            const double hz = std::max(0.1, get_parameter("publish_rate").as_double());
            pub_timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / hz),
                                           [this] { publish(); });
        }

        const auto topic = get_parameter("input_topic").as_string();
        const auto depth = static_cast<size_t>(std::max<int64_t>(1, get_parameter("queue_depth").as_int()));
        sub_ = create_subscription<PointCloud2>(
            topic, depth, [this](PointCloud2::ConstSharedPtr m) { on_scan(*m); });

        std::string names;
        for (const auto& l : lanes_) names += (names.empty() ? "" : " + ") + l->name;
        RCLCPP_INFO(get_logger(),
                    "Listening on %s. Running: %s. Map: %.2f m voxels, inflation %.2f m, heat %.2f "
                    "m, window %.1f m. Sensor at NED [%.2f %.2f %.2f]%s%s%s.",
                    topic.c_str(), names.c_str(), g.resolution, g.inflation, g.heat_radius,
                    g.window, origin_.x(), origin_.y(), origin_.z(),
                    publish_lane_ ? ", publishing " : "",
                    publish_lane_ ? publish_lane_->name.c_str() : "",
                    writer_ ? ", recording" : "");
    }

    ~VoxelMapLive() override { summary(); }

private:
    Eigen::Vector3d vec3(const std::string& name) {
        const auto v = get_parameter(name).as_double_array();
        if (v.size() != 3) throw std::runtime_error(name + " must have exactly 3 elements");
        return {v[0], v[1], v[2]};
    }

    void on_scan(const PointCloud2& msg) {
        if (max_scans_ > 0 && n_scans_ >= max_scans_) return;

        // ---- 1. Preprocess (lidar_preprocessor) ------------------------------------------
        const auto t0 = Clock::now();
        const std::size_t n_in = static_cast<std::size_t>(msg.width) * msg.height;
        const double min_sq = min_range_ * min_range_, max_sq = max_range_ * max_range_;
        hits_.clear();
        hits_.reserve(n_in);
        seen_.clear();

        sensor_msgs::PointCloud2ConstIterator<float> it_x(msg, "x"), it_y(msg, "y"), it_z(msg, "z");
        for (; it_x != it_x.end(); ++it_x, ++it_y, ++it_z) {
            const Eigen::Vector3d p_flu(*it_x, *it_y, *it_z);
            if (!p_flu.allFinite()) continue;
            const double r_sq = p_flu.squaredNorm();
            if (r_sq < min_sq || (max_range_ > 0.0 && r_sq > max_sq)) continue;
            // FLU -> FRD is a 180 deg roll about x; then body -> NED.
            const Eigen::Vector3d p_ned =
                origin_ + R_ned_body_ * Eigen::Vector3d(p_flu.x(), -p_flu.y(), -p_flu.z());
            if (downsample_ > 0.0) {
                const Eigen::Vector3i key = (p_ned / downsample_).array().floor().cast<int>();
                if (!seen_.insert(key).second) continue;
            }
            hits_.push_back(p_ned);
        }
        const double pre_ms = ms_since(t0);

        // ---- 2. Voxel map, once per lane (minimum_snap_manager::lidar_cb) ------------------
        const bool counted = n_scans_ >= warmup_;
        const std::size_t n = lanes_.size();
        std::vector<double> upd(n, 0.0), fr(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t k = (n_scans_ + j) % n;   // alternate the order when both run
            Lane& lane = *lanes_[k];
#ifdef COAST_HAVE_GPU
            coast_phase::set_lane(lane.name);   // phase timers record under this lane
#endif
            const auto t1 = Clock::now();
            lane.update(origin_, hits_);
            upd[k] = ms_since(t1);
            if (time_frontier_) fr[k] = lane.time_frontier();
#ifdef COAST_HAVE_GPU
            coast_phase::after_scan(counted, upd[k]);
#endif
        }

        // ---- Bookkeeping (not timed) -----------------------------------------------------
        if (writer_) writer_->write(origin_, hits_);
        const Lane& first = *lanes_.front();
        if (csv_) {
            csv_ << n_scans_ << ',' << n_in << ',' << hits_.size() << ',' << pre_ms;
            for (std::size_t k = 0; k < n; ++k) csv_ << ',' << upd[k] << ',' << fr[k];
            csv_ << ',' << first.num_free() << ',' << first.num_raw() << ','
                 << first.num_inflated() << ',' << first.num_heat() << '\n';
        }
        for (std::size_t k = 0; k < n; ++k) {
            Lane& l = *lanes_[k];
            if (counted) { l.upd_ms.push_back(upd[k]); l.fr_ms.push_back(fr[k]); }
            l.win_ms += upd[k];
            ++l.win_n;
        }
        if (counted) pre_ms_.push_back(pre_ms);
        if (n_scans_ == 0) first_scan_ = Clock::now();
        ++n_scans_;
        win_in_ += n_in;
        win_out_ += hits_.size();
        win_pre_ += pre_ms;

        if (n_scans_ % report_every_ == 0) report_window(first);
        if (max_scans_ > 0 && n_scans_ >= max_scans_) {
            RCLCPP_INFO(get_logger(), "Reached max_scans (%ld), shutting down.", max_scans_);
            rclcpp::shutdown();
        }
    }

    void report_window(const Lane& first) {
        const double k = static_cast<double>(report_every_);
        const double elapsed_s = ms_since(first_scan_) / 1e3;
        rate_ = (n_scans_ - 1) / std::max(elapsed_s, 1e-9);
        std::string times;
        char buf[96];
        for (const auto& l : lanes_) {
            l->last_window_mean = l->win_n ? l->win_ms / l->win_n : 0.0;
            std::snprintf(buf, sizeof buf, "%s%s %.2f ms", times.empty() ? "" : " | ",
                          l->name.c_str(), l->last_window_mean);
            times += buf;
            l->win_ms = 0.0;
            l->win_n = 0;
        }
        RCLCPP_INFO(get_logger(),
                    "%ld scans | update_from_scan: %s | preprocess %.2f ms | %.0f -> %.0f pts/scan | "
                    "%.1f scans/s | map: %zu occupied, %zu inflated, %zu heat",
                    n_scans_, times.c_str(), win_pre_ / k, win_in_ / k, win_out_ / k, rate_,
                    first.num_raw(), first.num_inflated(), first.num_heat());
#ifdef COAST_HAVE_GPU
        if (coast_phase::enabled()) {   // live per-phase breakdown over the same window
            for (const auto& l : lanes_) {
                const auto b = coast_phase::take_window(l->name);
                if (b.scans == 0) continue;
                char line[200];
                std::snprintf(line, sizeof line,
                              "%s %6.1f ms = raycast %.1f + mark %.1f + infl+heat %.1f + kd-tree "
                              "%.1f + other %.1f",
                              l->name.c_str(), b.total, b.raycast, b.mark + b.prune, b.infl_heat,
                              b.kd, b.other);
                l->breakdown = line;
                RCLCPP_INFO(get_logger(), "  %s", line);
            }
        }
#endif
        win_in_ = win_out_ = 0;
        win_pre_ = 0.0;
    }

    void publish() {
        if (!publish_lane_ || n_scans_ == 0) return;
        const auto stamp = now();
        PointCloud2 occ, infl, heat, hits;
        publish_lane_->fill(occ, infl, heat, res_);
        fill_points(hits);
        for (auto* m : {&occ, &infl, &heat, &hits}) {
            m->header.stamp = stamp;
            m->header.frame_id = map_frame_;
        }
        pub_occ_->publish(occ);
        pub_infl_->publish(infl);
        pub_heat_->publish(heat);
        pub_hits_->publish(hits);

        visualization_msgs::msg::Marker label;
        label.header.stamp = stamp;
        label.header.frame_id = label_frame_;
        label.ns = "voxelmap";
        label.id = 0;
        label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        label.action = visualization_msgs::msg::Marker::ADD;
        label.pose.position.z = 3.0;
        label.pose.orientation.w = 1.0;
        label.scale.z = 0.45;
        label.color.r = label.color.g = label.color.b = 1.0f;
        label.color.a = 1.0f;
        std::string text;
        char buf[96];
        for (const auto& l : lanes_) {
            if (!l->breakdown.empty()) {
                text += l->breakdown + "\n";
            } else {
                std::snprintf(buf, sizeof buf, "%s: %.1f ms/scan\n", l->name.c_str(), l->last_window_mean);
                text += buf;
            }
        }
        std::snprintf(buf, sizeof buf, "%.1f scans/s, showing %s map", rate_, publish_lane_->name.c_str());
        label.text = text + buf;
        pub_label_->publish(label);
    }

    void fill_points(PointCloud2& msg) const {
        start_cloud(msg, hits_.size(), false);
        sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
        for (const auto& p : hits_) {
            *x = static_cast<float>(p.x()); ++x;
            *y = static_cast<float>(p.y()); ++y;
            *z = static_cast<float>(p.z()); ++z;
        }
    }

    void summary() {
        if (writer_) {
            writer_->close();
            RCLCPP_INFO(get_logger(), "Recorded %u scans to %s", writer_->count(),
                        get_parameter("record_path").as_string().c_str());
        }
        if (pre_ms_.empty()) {
            RCLCPP_WARN(get_logger(), "%ld scans received; none past the %ld warm-up scans.",
                        n_scans_, warmup_);
            return;
        }
        const auto p = common::stats(pre_ms_);
        RCLCPP_INFO(get_logger(), "Summary over %zu scans (after %ld warm-up):\n"
                    "  preprocess        mean %.3f  median %.3f  p95 %.3f  max %.3f ms",
                    pre_ms_.size(), warmup_, p.mean, p.median, p.p95, p.max);
        for (const auto& l : lanes_) {
            const auto u = common::stats(l->upd_ms);
            RCLCPP_INFO(get_logger(), "  %s update_from_scan  mean %.3f  median %.3f  p95 %.3f  max %.3f ms",
                        l->name.c_str(), u.mean, u.median, u.p95, u.max);
            if (time_frontier_) {
                const auto f = common::stats(l->fr_ms);
                RCLCPP_INFO(get_logger(), "  %s get_unknown_frontier  mean %.3f  median %.3f  p95 %.3f ms",
                            l->name.c_str(), f.mean, f.median, f.p95);
            }
        }
#ifdef COAST_HAVE_GPU
        coast_phase::report_comparison();   // phase_table:=true only
#endif
    }

    // Parameters.
    double min_range_ = 0.1, max_range_ = 0.0, downsample_ = 0.0, res_ = 0.5;
    int64_t warmup_ = 10, max_scans_ = 0, report_every_ = 10;
    bool time_frontier_ = false;
    Eigen::Vector3d origin_;
    Eigen::Matrix3d R_ned_body_;
    std::string map_frame_, label_frame_;

    std::vector<std::unique_ptr<Lane>> lanes_;
    const Lane* publish_lane_ = nullptr;
    rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
    rclcpp::Publisher<PointCloud2>::SharedPtr pub_occ_, pub_infl_, pub_heat_, pub_hits_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub_label_;
    rclcpp::TimerBase::SharedPtr pub_timer_;
    std::unique_ptr<common::ScanWriter> writer_;
    std::ofstream csv_;

    // Per-scan scratch, reused to avoid reallocating every callback.
    std::vector<Eigen::Vector3d> hits_;
    std::unordered_set<Eigen::Vector3i, trajectory_planner::mapping::Vector3iHash> seen_;

    // Statistics.
    int64_t n_scans_ = 0;
    Clock::time_point first_scan_;
    std::vector<double> pre_ms_;
    std::size_t win_in_ = 0, win_out_ = 0;
    double win_pre_ = 0.0, rate_ = 0.0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
#ifdef COAST_HAVE_GPU
    coast_phase::init(&argc, &argv);   // libhtk's init in htk builds; nothing otherwise
#endif
    try {
        auto node = std::make_shared<VoxelMapLive>();
        rclcpp::spin(node);
    } catch (const std::exception& e) {   // bad parameters: say why instead of aborting
        std::fprintf(stderr, "voxelmap_live: %s\n", e.what());
        rclcpp::shutdown();
        return 1;
    }   // node (and its summary) destroyed here, before rclcpp is torn down
    rclcpp::shutdown();
    return 0;
}
