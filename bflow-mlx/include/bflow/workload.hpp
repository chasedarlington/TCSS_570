#pragma once

#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "bflow/config.hpp"
#include "bflow/voxelizer.hpp"

namespace bflow {
namespace fs = std::filesystem;
using Time = std::int64_t;
using Config = BFlowConfig;
constexpr std::string_view schedule_header =
    "prediction_number,reference_us,input_start_us,input_end_us_exclusive,"
    "left_start_idx,left_end_idx_exclusive,right_start_idx,right_end_idx_exclusive";
template <typename T>
T integer(std::string_view value) {
    T parsed{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument("Invalid integer: " + std::string(value));
    }
    return parsed;
}

struct Window {
    std::size_t number;
    Time reference;
    Time start;
    Time stop;
    bflow::EventIndexRange left, right;
};

inline std::vector<Window> read_schedule(const fs::path& path) {
    std::ifstream file(path);
    std::string line;
    auto strip_cr = [](std::string& value) {
        if (!value.empty() && value.back() == '\r') {
            value.pop_back();
        }
    };
    if (!std::getline(file, line)) {
        throw std::runtime_error("Cannot read workload schedule " + path.string());
    }
    strip_cr(line);
    if (line != schedule_header) {
        throw std::runtime_error("Unrecognized workload schedule header");
    }

    std::vector<Window> windows;
    while (std::getline(file, line)) {
        strip_cr(line);
        std::istringstream record(line);
        std::array<std::string, 8> fields;
        for (auto& field : fields) {
            if (!std::getline(record, field, ',')) {
                throw std::runtime_error("Incomplete workload schedule row");
            }
        }
        if (record.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("Unexpected workload schedule column");
        }
        const Window window{
            integer<std::size_t>(fields[0]), integer<Time>(fields[1]),
            integer<Time>(fields[2]), integer<Time>(fields[3]),
            {integer<std::uint64_t>(fields[4]), integer<std::uint64_t>(fields[5])},
            {integer<std::uint64_t>(fields[6]), integer<std::uint64_t>(fields[7])},
        };
        if (window.reference < Config::history_us ||
            window.reference > std::numeric_limits<Time>::max() - Config::future_us) {
            throw std::runtime_error("Workload reference exceeds supported TUM-VIE timestamps");
        }
        const auto bounds = bflow::extended_time_window(
            window.reference - Config::history_us,
            window.reference + Config::future_us, Config::input_bins);
        if (bounds != std::pair{window.start, window.stop} ||
            window.left.first > window.left.second || window.right.first > window.right.second ||
            window.number != windows.size() + 1 ||
            window.reference % Config::reference_stride_us != 0 ||
            (!windows.empty() &&
             window.reference - windows.back().reference != Config::reference_stride_us)) {
            throw std::runtime_error("Workload schedule violates model bounds or reference order");
        }
        windows.push_back(window);
    }
    if (windows.empty()) {
        throw std::runtime_error("Workload schedule is empty");
    }
    return windows;
}

}  // namespace bflow
