#pragma once

#include <string>

#include "bflow/config.hpp"
#include "bflow/layers.hpp"

namespace bflow {

struct ForwardDiagnostics {
    double feature_encoder_ms{};
    double correlation_pyramid_ms{};
    double context_encoder_ms{};
    double bezier_recurrent_ms{};
};

class BFlowNet {
public:
    explicit BFlowNet(const std::string& weights_path);

    void evaluate_weights() const { weights_.evaluate(); }
    [[nodiscard]] const auto& weight_metadata() const noexcept { return weights_.metadata(); }

    // Input [B,H,W,65]. Output [B,H,W,20]: x1..x10, y1..y10 in full-resolution pixels.
    // The graph stays lazy. Evaluate the returned array at the inference boundary.
    [[nodiscard]] mlx::core::array forward(
        const mlx::core::array& voxels,
        int iterations = BFlowConfig::default_iterations,
        bool optimize_correlation = false,
        ForwardDiagnostics* diagnostics = nullptr) const;

private:
    Weights weights_;
};

} // namespace bflow
