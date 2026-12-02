#include "scan_io.hpp"

#include <cstring>
#include <stdexcept>

namespace common {

namespace {
constexpr char kMagic[4] = {'C', 'V', 'M', 'S'};
constexpr std::uint32_t kVersion = 1;
constexpr std::streamoff kCountOffset = 8;   // after magic + version

template <class T> void put(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <class T> T get(std::ifstream& f) {
    T v;
    if (!f.read(reinterpret_cast<char*>(&v), sizeof(T)))
        throw std::runtime_error("scan file truncated");
    return v;
}
void put_vec(std::ofstream& f, const Eigen::Vector3d& p) {
    put(f, p.x()); put(f, p.y()); put(f, p.z());
}
Eigen::Vector3d get_vec(std::ifstream& f) {
    const double x = get<double>(f), y = get<double>(f), z = get<double>(f);
    return {x, y, z};
}
}  // namespace

ScanWriter::ScanWriter(const std::string& path) : f_(path, std::ios::binary) {
    if (!f_) throw std::runtime_error("cannot write " + path);
    f_.write(kMagic, 4);
    put(f_, kVersion);
    put(f_, std::uint32_t{0});   // patched in close()
}

ScanWriter::~ScanWriter() { close(); }

void ScanWriter::write(const Eigen::Vector3d& origin, const std::vector<Eigen::Vector3d>& hits) {
    put_vec(f_, origin);
    put(f_, static_cast<std::uint32_t>(hits.size()));
    for (const auto& h : hits) put_vec(f_, h);
    ++count_;
}

void ScanWriter::close() {
    if (!f_.is_open()) return;
    f_.seekp(kCountOffset);
    put(f_, count_);
    f_.close();
}

std::vector<Scan> load_scans(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, kMagic, 4) != 0)
        throw std::runtime_error(path + " is not a CVMS scan file");
    if (get<std::uint32_t>(f) != kVersion)
        throw std::runtime_error(path + ": unsupported version");
    std::vector<Scan> scans(get<std::uint32_t>(f));
    for (auto& s : scans) {
        s.origin = get_vec(f);
        s.hits.resize(get<std::uint32_t>(f));
        for (auto& h : s.hits) h = get_vec(f);
    }
    return scans;
}

}  // namespace common
