"""The Mac compiles the native filters with clang, which is stricter than
GCC (e.g. noexcept in function pointer types). Build them with clang here
too, when it's installed, so a Mac-only compile error shows up in the tests."""
import shutil

import pytest

from faceloop.native.build import library


@pytest.mark.skipif(not (shutil.which("clang") and shutil.which("clang++")), reason="no clang")
@pytest.mark.parametrize("args", [
    ("eedi2", "eedi2_shim.cpp", ["EEDI2.cpp", "VapourSynth.h", "VSHelper.h"], None, None),
    ("nnedi3", "nnedi3_shim.cpp", ["nnedi3.cpp", "cpufeatures.h", "VapourSynth.h", "VSHelper.h"], ["simd_neon.c"], None),
    ("hqx", "hqx_shim.cpp", ["hqx/hqx.h", "hqx/common.h"], None, ["hqx/hq2x.c", "hqx/hq3x.c", "hqx/hq4x.c", "hqx/init.c"]),
])
def test_native_filters_build_with_clang(monkeypatch, args):
    monkeypatch.setenv("CC", "clang")
    monkeypatch.setenv("CXX", "clang++")
    name, main, deps, arm, cfiles = args
    assert library(name, main, deps, arm_extra=arm, c_files=cfiles).exists()
