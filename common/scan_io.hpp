#pragma once
// A recorded scan sequence: the exact input the voxel map sees (sensor origin + hit points in
// world NED), so any implementation can be benchmarked and cross-checked on identical data.
//
// Binary format (little-endian):
//   char[4]  magic "CVMS"
//   uint32   version (1)
//   uint32   num_scans
//   per scan:
//     double[3] sensor origin (NED metres)
//     uint32    num_points
//     double[3] * num_points   hit points (NED metres)

#include <Eigen/Dense>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace common {

struct Scan {
    Eigen::Vector3d origin;
    std::vector<Eigen::Vector3d> hits;
};

/// Appends scans to a file as they arrive, so a long live recording never sits in RAM.
/// The scan count in the header is filled in by close() (or the destructor).
class ScanWriter {
public:
    explicit ScanWriter(const std::string& path);
    ~ScanWriter();
    void write(const Eigen::Vector3d& origin, const std::vector<Eigen::Vector3d>& hits);
    void close();
    std::uint32_t count() const { return count_; }

private:
    std::ofstream f_;
    std::uint32_t count_ = 0;
};

std::vector<Scan> load_scans(const std::string& path);

}  // namespace common
