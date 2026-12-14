#include <control_lab/planar_controller.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using control_lab::PlanarController;

PYBIND11_MODULE(native, m) {
    py::class_<PlanarController>(m, "PlanarController")
        .def(py::init<std::string_view, double>(), py::arg("method"), py::arg("hz"))
        .def("step", &PlanarController::step, py::arg("position"), py::arg("target"),
             py::arg("speed_cap"))
        .def("reset", &PlanarController::reset);
}
