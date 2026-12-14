#include <control_lab/planar_controller.hpp>
#include <cassert>

int main() {
    control_lab::PlanarController pid("pid", 30);
    auto start = pid.step({0, 0}, {0.2, -0.1}, 1);
    assert(start.first > 0.56 && start.second < -0.28);
    assert(pid.step({0, 0}, {0.2, -0.1}, 1) != start);
    pid.reset();
    assert(pid.step({0, 0}, {0.2, -0.1}, 1) == start);
    for (auto method : {"gentle", "baseline", "lqr", "mpc"}) {
        control_lab::PlanarController controller(method, 30);
        auto [x, y] = controller.step({0, 0}, {2, -2}, 1);
        assert(x > 0 && y == -x && std::abs(std::hypot(x, y) - 1) < 1e-12);
    }
}
