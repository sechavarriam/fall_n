#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/ci/annotate_array_bounds.sh, the annotation of the array-bounds warnings.

Run: py -3.12 tools/ci/test_annotate_array_bounds.py
(or py -3.12 -m pytest tools/ci/test_annotate_array_bounds.py)
It needs sh and awk on the PATH, as Git for Windows and MSYS2 provide them.
"""
import pathlib
import subprocess
import tempfile

SCRIPT = pathlib.Path(__file__).resolve().parent / "annotate_array_bounds.sh"
SOURCE = "D:/a/fall_n/fall_n"
EIGEN = "D:/a/_temp/msys64/ucrt64/include/eigen3/Eigen/src/Core/DenseStorage.h"
TEXT = "array subscript 6 is outside array bounds of 'double [6]' [-Warray-bounds=]"


def annotate(log: str | None) -> str:
    """The annotation of a build log with this text, as the runner shows its message."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "build.log"
        if log is not None:
            path.write_text(log, encoding="utf-8", newline="\n")
        out = subprocess.run(["sh", SCRIPT.as_posix(), path.as_posix()], capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
    head = "::notice title=array-bounds::"
    assert out.startswith(head) and out.count("\n") == 1, out
    return out[len(head):-1].replace("%0A", "\n").replace("%25", "%")


def building(target: str) -> str:
    return f"[1/9] Building CXX object tests/CMakeFiles/{target}.dir/a/b.cpp.obj\n"


def warning(place: str, *frames: str, text: str = TEXT) -> str:
    """A GCC warning at `place`, inlined through `frames`, the innermost first."""
    chain = ",\n".join(f"    inlined from 'double f(int)' at {frame}:5" for frame in frames)
    head = f"In function 'double g(int)',\n{chain}:\n" if frames else ""
    return f"{head}{place}:7: warning: {text}\n{place}:7: note: at offset 48\n"


def test_a_log_without_warnings_gives_zero():
    assert annotate("[1/1] Linking CXX executable a.exe\n") == "0 warnings"
    assert annotate("") == "0 warnings"


def test_a_job_that_stops_before_the_build_does_not_report_zero():
    assert annotate(None) == "no build log"


def test_the_place_is_the_innermost_library_frame():
    log = building("test_mat_a") + warning(
        f"{EIGEN}:10", f"{EIGEN}:20", f"{SOURCE}/include/fall_n/mat/KoBathe3D.hh:1206",
        f"{SOURCE}/include/fall_n/Material.hh:9", f"{SOURCE}/tests/mat/a.cpp:3")
    assert annotate(log + log) == (
        f"2 warnings\n2 include/fall_n/mat/KoBathe3D.hh:1206\n    [test_mat_a] {TEXT}")


def test_the_location_of_the_warning_comes_before_its_frames():
    log = warning(f"{SOURCE}/include/fall_n/mesh/Cell.hh:235",
                  f"{SOURCE}/include/fall_n/Model.hh:9")
    assert annotate(log).splitlines()[1] == "1 include/fall_n/mesh/Cell.hh:235"


def test_a_chain_without_a_library_frame_names_the_program_or_the_location():
    log = (building("test_a") + warning(f"{EIGEN}:10", f"{SOURCE}/tests/fe2/a.cpp:3") +
           building("test_b") + warning(f"{EIGEN}:11", f"{EIGEN}:30") +
           warning("D:\\a\\_temp\\include\\c++\\16.2.0\\array:210"))
    assert annotate(log).splitlines() == [
        "3 warnings",
        "1 no fall_n frame, 16.2.0/array:210", f"    [test_b] {TEXT}",
        "1 no fall_n frame, Core/DenseStorage.h:11", f"    [test_b] {TEXT}",
        "1 no fall_n frame, tests/fe2/a.cpp:3", f"    [test_a] {TEXT}"]


def test_frames_of_another_warning_are_not_carried_over():
    log = (warning(f"{EIGEN}:10", f"{SOURCE}/include/fall_n/Model.hh:9",
                   text="'x' may be used uninitialized [-Wmaybe-uninitialized]") +
           warning(f"{EIGEN}:11"))
    assert annotate(log).splitlines()[1] == "1 no fall_n frame, Core/DenseStorage.h:11"


def test_a_long_list_stays_under_the_limit_of_the_runner():
    text = "array subscript 100% \u2018" + "x" * 400 + "\u2019 [-Warray-bounds=]"
    log = "".join(building("test_" + "n" * 40) +
                  warning(f"{SOURCE}/include/fall_n/mat/{'L' * 60}{i:02}.hh:1000", text=text)
                  for i in range(40))
    message = annotate(log)
    assert len(message) <= 4096
    lines = message.splitlines()
    assert lines[0] == "40 warnings"
    shown = sum(line.startswith("1 include/") for line in lines)
    assert 10 <= shown <= 15
    assert lines[-1] == f"{40 - shown} more places"
    assert "array subscript 100% xxx" in lines[2]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
