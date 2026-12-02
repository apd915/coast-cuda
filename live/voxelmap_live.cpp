// Live CPU voxel map: Livox Mid-360 -> COAST's SparseVoxelGrid, timed per scan.
//
// Per incoming scan this does what COAST does on the vehicle, in one process:
//   1. Preprocess, as roscopter's lidar_preprocessor does: drop non-finite points and points
//      outside [min_range, max_range], convert sensor FLU -> body FRD -> world NED, and
//      optionally keep one point per downsample_voxel cell.
//   2. Apply the scan to the map, as minimum_snap_manager::lidar_cb does:
//      grid.update_from_scan(sensor_origin, hits).
// Both steps are timed separately. Only step 2 is the voxel map.
//
// The sensor pose is STATIC (parameters), for a LiDAR sitting on the bench. On the vehicle,
// lidar_preprocessor takes the pose from the state estimate instead.
//
// With record_path set, every processed scan (origin + NED hits, i.e. exactly what
// update_from_scan received) is written to a .cvms file, so bench_cpu (and later the GPU
// version) can replay the same live data.

#include "grid_config.hpp"
#include "scan_io.hpp"
#include "stats.hpp"

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;
using trajectory_planner::mapping::SparseVoxelGrid;
using trajectory_planner::mapping::Vector3iHash;

namespace {
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
}  // namespace

class VoxelMapLive : public rclcpp::Node {
public:
    VoxelMapLive() : Node("voxelmap_live") {
        // Input and preprocessing (lidar_preprocessor's parameters and defaults).
        declare_parameter("input_topic", "/livox/lidar");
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
        declare_parameter("report_every", 50);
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
        warmup_ = get_parameter("warmup_scans").as_int();
        max_scans_ = get_parameter("max_scans").as_int();
        report_every_ = std::max<int64_t>(1, get_parameter("report_every").as_int());
        time_frontier_ = get_parameter("time_frontier").as_bool();

        origin_ = vec3("sensor_position_ned");
        const Eigen::Vector3d rpy = vec3("sensor_rpy_deg") * M_PI / 180.0;
        R_ned_body_ = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                       Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                       Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();

        grid_.emplace(common::make_grid(g));

        if (const auto p = get_parameter("record_path").as_string(); !p.empty()) {
            writer_ = std::make_unique<common::ScanWriter>(p);
        }
        if (const auto p = get_parameter("csv_path").as_string(); !p.empty()) {
            csv_.open(p);
            csv_ << "scan,points_in,points_out,preprocess_ms,update_ms,frontier_ms,"
                    "free,occupied_raw,occupied_inflated,heat\n";
        }

        const auto topic = get_parameter("input_topic").as_string();
        sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            topic, 10, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { on_scan(*m); });

        RCLCPP_INFO(get_logger(),
                    "Listening on %s. Map: %.2f m voxels, inflation %.2f m, heat %.2f m, window "
                    "%.1f m. Sensor at NED [%.2f %.2f %.2f]%s%s.",
                    topic.c_str(), g.resolution, g.inflation, g.heat_radius, g.window,
                    origin_.x(), origin_.y(), origin_.z(),
                    writer_ ? ", recording to " : "",
                    writer_ ? get_parameter("record_path").as_string().c_str() : "");
    }

    ~VoxelMapLive() override { summary(); }

private:
    Eigen::Vector3d vec3(const std::string& name) {
        const auto v = get_parameter(name).as_double_array();
        if (v.size() != 3) throw std::runtime_error(name + " must have exactly 3 elements");
        return {v[0], v[1], v[2]};
    }

    void on_scan(const sensor_msgs::msg::PointCloud2& msg) {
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

        // ---- 2. Voxel map (minimum_snap_manager::lidar_cb) ------------------------------
        const auto t1 = Clock::now();
        grid_->update_from_scan(origin_, hits_);
        const double upd_ms = ms_since(t1);

        double fr_ms = 0.0;
        if (time_frontier_) {
            const auto t2 = Clock::now();
            volatile std::size_t n = grid_->get_unknown_frontier().size();
            (void)n;
            fr_ms = ms_since(t2);
        }

        // ---- Bookkeeping (not timed) -----------------------------------------------------
        if (writer_) writer_->write(origin_, hits_);
        if (csv_) {
            csv_ << n_scans_ << ',' << n_in << ',' << hits_.size() << ',' << pre_ms << ','
                 << upd_ms << ',' << fr_ms << ',' << grid_->num_free() << ',' << grid_->num_raw()
                 << ',' << grid_->num_inflated() << ',' << grid_->get_heat().size() << '\n';
        }
        if (n_scans_ >= warmup_) {
            pre_ms_.push_back(pre_ms);
            upd_ms_.push_back(upd_ms);
            fr_ms_.push_back(fr_ms);
        }
        if (n_scans_ == 0) first_scan_ = Clock::now();
        ++n_scans_;
        win_in_ += n_in;
        win_out_ += hits_.size();
        win_upd_ += upd_ms;
        win_pre_ += pre_ms;

        if (n_scans_ % report_every_ == 0) {
            const double k = static_cast<double>(report_every_);
            const double elapsed_s = ms_since(first_scan_) / 1e3;
            RCLCPP_INFO(get_logger(),
                        "%ld scans | last %ld: %.0f -> %.0f pts/scan, preprocess %.2f ms, "
                        "update_from_scan %.2f ms | processing %.1f scans/s | map: %zu free, "
                        "%zu occupied, %zu inflated",
                        n_scans_, report_every_, win_in_ / k, win_out_ / k, win_pre_ / k,
                        win_upd_ / k, (n_scans_ - 1) / std::max(elapsed_s, 1e-9),
                        grid_->num_free(), grid_->num_raw(), grid_->num_inflated());
            win_in_ = win_out_ = 0;
            win_upd_ = win_pre_ = 0.0;
        }
        if (max_scans_ > 0 && n_scans_ >= max_scans_) {
            RCLCPP_INFO(get_logger(), "Reached max_scans (%ld), shutting down.", max_scans_);
            rclcpp::shutdown();
        }
    }

    void summary() {
        if (writer_) {
            writer_->close();
            RCLCPP_INFO(get_logger(), "Recorded %u scans to %s", writer_->count(),
                        get_parameter("record_path").as_string().c_str());
        }
        if (upd_ms_.empty()) {
            RCLCPP_WARN(get_logger(), "%ld scans received; none past the %ld warm-up scans.",
                        n_scans_, warmup_);
            return;
        }
        const auto u = common::stats(upd_ms_), p = common::stats(pre_ms_);
        RCLCPP_INFO(get_logger(),
                    "Summary over %zu scans (after %ld warm-up):\n"
                    "  update_from_scan  mean %.3f  median %.3f  p95 %.3f  max %.3f ms\n"
                    "  preprocess        mean %.3f  median %.3f  p95 %.3f  max %.3f ms",
                    upd_ms_.size(), warmup_, u.mean, u.median, u.p95, u.max,
                    p.mean, p.median, p.p95, p.max);
        if (time_frontier_) {
            const auto f = common::stats(fr_ms_);
            RCLCPP_INFO(get_logger(), "  get_unknown_frontier mean %.3f  median %.3f  p95 %.3f ms",
                        f.mean, f.median, f.p95);
        }
    }

    // Parameters.
    double min_range_ = 0.1, max_range_ = 0.0, downsample_ = 0.0;
    int64_t warmup_ = 10, max_scans_ = 0, report_every_ = 50;
    bool time_frontier_ = false;
    Eigen::Vector3d origin_;
    Eigen::Matrix3d R_ned_body_;

    std::optional<SparseVoxelGrid> grid_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
    std::unique_ptr<common::ScanWriter> writer_;
    std::ofstream csv_;

    // Per-scan scratch, reused to avoid reallocating every callback.
    std::vector<Eigen::Vector3d> hits_;
    std::unordered_set<Eigen::Vector3i, Vector3iHash> seen_;

    // Statistics.
    int64_t n_scans_ = 0;
    Clock::time_point first_scan_;
    std::vector<double> pre_ms_, upd_ms_, fr_ms_;
    std::size_t win_in_ = 0, win_out_ = 0;
    double win_upd_ = 0.0, win_pre_ = 0.0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    {
        auto node = std::make_shared<VoxelMapLive>();
        rclcpp::spin(node);
    }   // node (and its summary) destroyed here, before rclcpp is torn down
    rclcpp::shutdown();
    return 0;
}
