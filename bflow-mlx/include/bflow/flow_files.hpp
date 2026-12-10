#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "bflow/config.hpp"

namespace bflow {
namespace mx = mlx::core;

inline constexpr char controls_key[] = "control_points";
inline constexpr char sampled_controls_key[] = "sampled_controls";
inline constexpr char sampled_layout[] = "mocap-grid-v1";
inline constexpr int sample_start = 30;
inline constexpr int sample_stride = 60;
inline constexpr int reference_digits = 8;
using Controls = std::array<float, BFlowConfig::control_channels>;
using Metadata = std::unordered_map<std::string, std::string>;

inline const std::vector<std::pair<int, int>>& sample_points() {
    static const auto points = [] {
        std::vector<std::pair<int, int>> result;
        for (int y = sample_start; y < BFlowConfig::sensor_height; y += sample_stride) {
            for (int x = sample_start; x < BFlowConfig::sensor_width; x += sample_stride) {
                result.emplace_back(x, y);
            }
        }
        return result;
    }();
    return points;
}

inline std::filesystem::path prediction_path(const std::filesystem::path& folder,
                                              std::int64_t reference) {
    std::ostringstream name;
    name << "flow-" << std::setw(reference_digits) << std::setfill('0')
         << reference << ".safetensors";
    return folder / name.str();
}

inline std::filesystem::path samples_path(std::filesystem::path dense) {
    return dense.replace_extension(".samples.safetensors");
}

inline void save_tensor(const std::filesystem::path& path, const std::string& key,
                        const mx::array& array, const Metadata& metadata) {
    auto temporary = path;
    temporary.replace_extension(".partial.safetensors");
    mx::save_safetensors(temporary.string(), {{key, array}}, metadata);
    std::filesystem::rename(temporary, path);
}

inline std::vector<Controls> sample_controls(mx::array dense) {
    using C = BFlowConfig;
    if (dense.shape() != mx::Shape{1, C::sensor_height, C::sensor_width, C::control_channels} ||
        dense.dtype() != mx::float32) {
        throw std::runtime_error("Unexpected dense control tensor shape or dtype");
    }
    dense = mx::contiguous(dense);
    mx::eval(dense);
    const float* data = dense.data<float>();

    std::vector<Controls> result;
    result.reserve(sample_points().size());
    for (const auto& [x, y] : sample_points()) {
        Controls controls{};
        std::copy_n(data + (y * C::sensor_width + x) * C::control_channels,
                    C::control_channels, controls.begin());
        if (!std::all_of(controls.begin(), controls.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Nonfinite sampled control points");
        }
        result.push_back(controls);
    }
    return result;
}

inline void save_sample_controls(const std::filesystem::path& dense_path, const mx::array& dense,
                                 Metadata metadata) {
    const auto controls = sample_controls(dense);
    std::vector<float> flattened;
    flattened.reserve(controls.size() * BFlowConfig::control_channels);
    for (const auto& row : controls) {
        flattened.insert(flattened.end(), row.begin(), row.end());
    }
    metadata["sample_layout"] = sampled_layout;
    const auto array = mx::array(flattened.begin(),
                                 {static_cast<int>(controls.size()), BFlowConfig::control_channels},
                                 mx::float32);
    save_tensor(samples_path(dense_path), sampled_controls_key, array, metadata);
}

inline void require_metadata(const Metadata& metadata, const std::string& key,
                             const std::string& expected) {
    const auto iter = metadata.find(key);
    if (iter == metadata.end() || iter->second != expected) {
        throw std::runtime_error("Prediction cache metadata mismatch for " + key);
    }
}

}  // namespace bflow
