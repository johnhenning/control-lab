#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace control_lab {

// Tracking for simulated planar integrators. One instance per episode.
class PlanarController {
    enum class Method { baseline, gentle, pid, lqr, mpc };
    struct Axis {
        std::optional<double> previous;
        double integral = 0;
    };
    static constexpr double limit = 2.0, effort = 0.1;
    Method method;
    double dt;
    std::array<Axis, 2> axes{};
    double riccati = 1.0;

    static Method parse(std::string_view name) {
        if (name == "baseline") return Method::baseline;
        if (name == "gentle") return Method::gentle;
        if (name == "pid") return Method::pid;
        if (name == "lqr") return Method::lqr;
        if (name == "mpc") return Method::mpc;
        throw std::invalid_argument("Unknown tracking method");
    }

    static double checked(double x) {
        if (!std::isfinite(x)) throw std::invalid_argument("Expected finite value");
        return x;
    }

    static double clip(double x) { return std::clamp(checked(x), -limit, limit); }

    double pid(Axis& state, double error) const {
        const double slope = state.previous ? (error - *state.previous) / dt : 0;
        const double base = 2.8 * error + 0.025 * slope;
        double delta = 0.06 * error * dt;
        if (delta > 0)
            delta = std::min(delta, std::max(0.0, limit - base - state.integral));
        else
            delta = std::max(delta, std::min(0.0, -limit - base - state.integral));
        state = {error, clip(state.integral + delta)};
        return clip(base + state.integral);
    }

    // Constant target, 12 predicted positions. Mirror tracking.mpc's projected
    // gradient iteration, including its zero initialization on every tick.
    double mpc(double position, double target) const {
        constexpr int n = 12;
        const double bound = checked(effort + dt * dt * n * (n + 1) / 2);
        const double momentum = (std::sqrt(bound) - std::sqrt(effort)) /
                                (std::sqrt(bound) + std::sqrt(effort));
        std::array<double, n> u{}, y{}, errors{};
        for (int iteration = 0; iteration < 1000; ++iteration) {
            double x = position;
            for (int i = 0; i < n; ++i) {
                x += dt * y[i];
                errors[i] = x - target;
            }
            double tail = 0, residual = 0;
            for (int i = n - 1; i >= 0; --i) {
                tail += errors[i];
                const double gradient = effort * y[i] + dt * tail;
                const double value = clip(y[i] - gradient / bound);
                residual = std::max(residual, std::abs(value - y[i]));
                y[i] = value + momentum * (value - u[i]);
                u[i] = value;
            }
            if (residual <= 1e-8 * (effort / bound)) return u[0];
        }
        throw std::runtime_error("MPC iteration limit reached");
    }

    double velocity(Axis& state, double position, double target) const {
        const double error = checked(target - position);
        switch (method) {
            case Method::pid: return pid(state, error);
            case Method::lqr: return clip(error * dt * riccati / (effort + dt * dt * riccati));
            case Method::mpc: return mpc(position, target);
            case Method::gentle: return clip(error * 1.2);
            default: return clip(error * 2.8);
        }
    }

public:
    using Point = std::pair<double, double>;

    PlanarController(std::string_view name, double hz) : method(parse(name)) {
        if (checked(hz) <= 0) throw std::invalid_argument("Expected positive frequency");
        dt = checked(1.0 / hz);
        if (method == Method::lqr) {
            for (int i = 1; i < 30; ++i)
                riccati = 1 + effort * riccati / checked(effort + dt * dt * riccati);
        }
    }

    void reset() noexcept { axes = {}; }

    Point step(Point position, Point target, double speed_cap) {
        if (checked(speed_cap) <= 0) throw std::invalid_argument("Expected positive speed cap");
        // Commit both PID axes together only after both calculations succeed.
        auto next = axes;
        const double x = velocity(next[0], position.first, target.first);
        const double y = velocity(next[1], position.second, target.second);
        const double scale = std::max(1.0, std::hypot(x, y) / speed_cap);
        axes = next;
        return {x / scale, y / scale};
    }
};

}  // namespace control_lab
