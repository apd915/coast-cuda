#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

namespace common {

struct Stats {
    double mean = 0, median = 0, p95 = 0, max = 0;
};

inline Stats stats(std::vector<double> v) {
    if (v.empty()) return {};
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        return v[std::min(v.size() - 1, static_cast<std::size_t>(p * v.size()))];
    };
    return {std::accumulate(v.begin(), v.end(), 0.0) / v.size(), pct(0.5), pct(0.95), v.back()};
}

}  // namespace common
