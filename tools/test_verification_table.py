#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/verification_table.py, the page of verification results.

Run: py -3.12 tools/test_verification_table.py
(or py -3.12 -m pytest tools/test_verification_table.py)
"""
import contextlib
import io
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verification_table as vt  # noqa: E402


LINE = ('{"test": "t", "quantity": "q", "observed": 1.0, "reference": 1.0, '
        '"tol": 0.1, "pass": true, "source": "s"}\n')


def run(args: list[str]) -> tuple[int, str]:
    """Exit code and output of the script."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = vt.main(args)
    return code, out.getvalue()


def cell(observed, reference, tol, passed=True):
    return vt.observed_cell({"observed": observed, "reference": reference, "tol": tol,
                             "pass": passed})


def test_numbers_take_significant_digits_and_a_short_exponent():
    assert vt.number(0.6366197723675814, 4) == "0.6366"
    assert vt.number(1.0e-10, 3) == "1e-10"
    assert vt.number(123456.0, 3) == "1.23e5"
    assert vt.number(0.0, 3) == "0"
    assert vt.number(None, 3) == "not finite"


def test_observed_value_near_its_reference_is_written_as_the_reference():
    assert cell(2.0003, 2.0, 0.15) == "≈ 2"
    assert cell(1.0000143, 1.0, 1.0e-4) == "≈ 1"
    assert cell(1.9718, 2.0, 0.1) == "1.97"


def test_a_quantity_against_zero_is_written_as_a_bound():
    assert cell(3.0e-15, 0.0, 1.0e-14) == "≤ tol"
    assert cell(3.0e-13, 0.0, 1.0e-14, passed=False) == "3e-13"
    assert cell(1.0e-16, 3.9e-17, 0.005) == "≤ tol"


def test_a_zero_tolerance_writes_equality():
    assert cell(0.5, 0.5, 0.0) == "= 0.5"
    assert cell(0.5000001, 0.5, 0.0, passed=False) == "0.5"


def test_cells_escape_markdown():
    assert vt.escape("M_full | a*b <x>") == "M\\_full \\| a\\*b \\<x\\>"


def test_check_fails_on_a_stale_page_and_on_missing_records():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        build = root / "build"
        (build / "verification").mkdir(parents=True)
        (root / "docs" / "reference").mkdir(parents=True)
        args = ["--build", str(build), "--root", str(root)]
        assert vt.main(args) == 1  # no records at all
        for test in vt.TESTS:
            (build / "verification" / f"{test}.jsonl").write_text(LINE, encoding="utf-8")
        assert vt.main(args + ["--check"]) == 1  # no page yet
        assert vt.main(args) == 0
        assert vt.main(args + ["--check"]) == 0
        (build / "verification" / "elem.patch.jsonl").write_text(LINE.replace("1.0,", "2.0,", 1),
                                                                 encoding="utf-8")
        assert vt.main(args + ["--check"]) == 1


def test_records_outside_the_list_stop_the_script_and_are_named():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        records = root / "build" / "verification"
        records.mkdir(parents=True)
        (root / "docs" / "reference").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / "tests" / "CMakeLists.txt").write_text(
            "fall_n_test(solve cutback\n    LIBS FULL  LABEL unit)\n", encoding="utf-8")
        args = ["--build", str(root / "build"), "--root", str(root)]
        for test in vt.TESTS:
            (records / f"{test}.jsonl").write_text(LINE, encoding="utf-8")
        assert run(args)[0] == 0
        assert run(args + ["--check"])[0] == 0
        page = (root / vt.PAGE).read_text(encoding="utf-8")

        # A test that was renamed, and a registered one that is not in the list.
        (records / "beam.corotational.jsonl").write_text(LINE, encoding="utf-8")
        (records / "solve.cutback.jsonl").write_text(LINE, encoding="utf-8")
        for call in (args, args + ["--check"]):
            code, out = run(call)
            first, second = out.splitlines()
            assert code == 1
            assert "beam.corotational.jsonl: no registered test" in first
            assert "Delete the file" in first
            assert "solve.cutback.jsonl: the test solve.cutback is not in TESTS" in second
        assert (root / vt.PAGE).read_text(encoding="utf-8") == page

        # A test that records under a wrong id gives both messages.
        (records / "elem.patch.jsonl").rename(records / "elem.pach.jsonl")
        out = run(args)[1]
        assert "elem.pach.jsonl: no registered test" in out
        assert "no verification records of elem.patch in" in out
        (records / "elem.pach.jsonl").rename(records / "elem.patch.jsonl")

        (records / "beam.corotational.jsonl").unlink()
        (records / "solve.cutback.jsonl").unlink()
        assert run(args + ["--check"])[0] == 0


def test_every_listed_test_is_registered():
    root = HERE.parent
    registered = {name for name, _, _ in vt.test_inventory.inventory(root)}
    assert set(vt.TESTS) <= registered


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
