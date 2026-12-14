#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace control_lab {

// Deterministic Humanoid-v5 simulation inference. The caller verifies checkpoint
// identity and supplies each tensor flattened in C order (input, output).
class Actor {
    using Weights = std::map<std::string, std::vector<double>>;
    static constexpr std::size_t inputs = 348, outputs = 17;
    bool tqc_;
    std::vector<float> w1_, w2_, w3_, b1_, b2_, b3_;
    std::array<double, inputs> mean_{}, sigma_{};

    static float as_float(double x) {
        if (!(std::abs(x) <= std::numeric_limits<float>::max()))
            throw std::invalid_argument("Expected finite float32 value");
        return static_cast<float>(x);
    }

    static const std::vector<double>& tensor(const Weights& weights, const std::string& key,
                                             std::size_t length) {
        const auto it = weights.find(key);
        if (it == weights.end() || it->second.size() != length)
            throw std::invalid_argument("Missing or incorrectly sized tensor: " + key);
        return it->second;
    }

    static std::vector<float> layer(const Weights& weights, const std::string& key,
                                    std::size_t length) {
        const auto& flat = tensor(weights, key, length);
        std::vector<float> result(length);
        std::transform(flat.begin(), flat.end(), result.begin(), as_float);
        return result;
    }

    static float accumulate(float x, float w, float y) {
#ifdef FP_FAST_FMAF
        return std::fma(x, w, y);
#else
        return x * w + y;
#endif
    }

    // Keep adjacent output channels contiguous for vectorized updates. Apply
    // bias only after the dot product, matching the reference operation order.
    template <std::size_t out, std::size_t in>
    static std::array<float, out> dense(const std::array<float, in>& x,
                                        const std::vector<float>& weights,
                                        const std::vector<float>& bias) {
        std::array<float, out> y{};
        // Skip inactive ReLU rows. Otherwise reuse each output over four inputs.
        constexpr std::size_t block = in == 512 ? 1 : 4;
        static_assert(in % block == 0);
        for (std::size_t i = 0; i < in; i += block) {
            if constexpr (block == 1) {
                if (x[i] == 0) continue;
            }
            const float* row = weights.data() + i * out;
            for (std::size_t j = 0; j < out; ++j) {
                float v = y[j];
                for (std::size_t k = 0; k < block; ++k)
                    v = accumulate(x[i + k], row[k * out + j], v);
                y[j] = v;
            }
        }
        for (std::size_t j = 0; j < out; ++j) y[j] += bias[j];
        return y;
    }

    template <std::size_t width>
    std::vector<double> infer(const std::array<float, inputs>& x) const {
        const auto activate = [](auto& values) {
            for (float& value : values) {
                if constexpr (width == 512) value = std::max(value, 0.0f);
                else value = std::tanh(value);
            }
        };
        auto h1 = dense<width>(x, w1_, b1_);
        activate(h1);
        auto h2 = dense<width>(h1, w2_, b2_);
        activate(h2);
        auto y = dense<outputs>(h2, w3_, b3_);
        std::vector<double> result(outputs);
        for (std::size_t j = 0; j < outputs; ++j) {
            if constexpr (width == 512)
                result[j] = -0.4f + 0.5f * (std::tanh(y[j]) + 1.0f) * 0.8f;
            else
                result[j] = std::clamp(y[j], -0.4f, 0.4f);
            if (!std::isfinite(result[j])) throw std::invalid_argument("Invalid policy output");
        }
        return result;
    }

public:
    Actor(std::string name, Weights weights) : tqc_(name == "tqc") {
        if (!tqc_ && name != "ppo") throw std::invalid_argument("Unknown actor");
        if (weights.size() != (tqc_ ? 8u : 6u))
            throw std::invalid_argument("Unexpected policy tensor count");
        const std::size_t width = tqc_ ? 512 : 64;
        w1_ = layer(weights, "w1", inputs * width);
        w2_ = layer(weights, "w2", width * width);
        w3_ = layer(weights, "w3", width * outputs);
        b1_ = layer(weights, "b1", width);
        b2_ = layer(weights, "b2", width);
        b3_ = layer(weights, "b3", outputs);
        if (tqc_) {
            const auto& mean = tensor(weights, "mean", inputs);
            const auto& var = tensor(weights, "var", inputs);
            for (std::size_t i = 0; i < inputs; ++i) {
                if (!std::isfinite(mean[i]) || !std::isfinite(var[i]) || var[i] < 0)
                    throw std::invalid_argument("Invalid VecNormalize statistics");
                mean_[i] = mean[i];
                sigma_[i] = std::sqrt(var[i] + 1e-8);
            }
        }
    }

    std::vector<double> action(std::span<const double> observation) const {
        if (observation.size() != inputs)
            throw std::invalid_argument("Expected 348 Humanoid-v5 observations");
        std::array<float, inputs> x;
        for (std::size_t i = 0; i < inputs; ++i) {
            const double value = observation[i];
            if (!std::isfinite(value)) throw std::invalid_argument("Expected finite observation");
            x[i] = tqc_ ? as_float(std::clamp((value - mean_[i]) / sigma_[i], -10.0, 10.0))
                        : as_float(value);
        }
        return tqc_ ? infer<512>(x) : infer<64>(x);
    }
};

}  // namespace control_lab
