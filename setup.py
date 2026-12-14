import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "control_lab.native",
            ["src/bindings.cpp"],
            include_dirs=["src/control_lab/include"],
            cxx_std=20,
            extra_compile_args=["/fp:strict" if sys.platform == "win32" else "-ffp-contract=off"],
        )
    ]
)
