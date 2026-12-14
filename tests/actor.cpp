#include <control_lab/actor.hpp>
#include <cassert>

namespace {
using control_lab::Actor;
using Weights = std::map<std::string, std::vector<double>>;

// Route one observation through asymmetric channels to test matrix orientation.
Weights fixture(int width) {
    Weights p;
    p["w1"].resize(348 * width);
    p["w2"].resize(width * width);
    p["w3"].resize(width * 17);
    p["b1"].resize(width);
    p["b2"].resize(width);
    p["b3"].resize(17);
    p["w1"][347 * width + 3] = 0.125;
    p["w2"][3 * width + 5] = 0.5;
    p["w3"][5 * 17 + 16] = -1;
    p["b3"][2] = 1;
    p["b3"][3] = -1;
    return p;
}

template <typename F>
void rejects(F operation) {
    try {
        operation();
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}
}  // namespace

int main() {
    std::array<double, 348> obs{};
    auto p = fixture(64);
    Actor ppo("ppo", p);
    obs.back() = 2;
    auto result = ppo.action(obs);
    assert(result.size() == 17 && result[2] == 0.4f && result[3] == -0.4f);
    assert(std::abs(result.back() + std::tanh(0.5 * std::tanh(0.25))) < 1e-7);
    rejects([&] { ppo.action({}); });
    obs.front() = std::numeric_limits<double>::infinity();
    rejects([&] { ppo.action(obs); });
    obs.front() = 0;
    rejects([&] { Actor("unknown", p); });
    p["b1"].pop_back();
    rejects([&] { Actor("ppo", p); });

    auto q = fixture(512);
    q["mean"].resize(348);
    q["var"].resize(348);
    q["mean"].back() = 1;
    q["var"].back() = 4;
    Actor tqc("tqc", q);
    obs.back() = 5;
    assert(std::abs(tqc.action(obs).back() + 0.4 * std::tanh(0.125)) < 1e-7);
    obs.back() = 100;
    assert(std::abs(tqc.action(obs).back() + 0.4 * std::tanh(0.625)) < 1e-7);
    obs.back() = -100;
    assert(tqc.action(obs).back() == 0);
    q["var"][1] = -1;
    rejects([&] { Actor("tqc", q); });
    q["var"][1] = 0;
    q["w3"][1] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { Actor("tqc", q); });
}
