#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/petsc_checks.py, the check that no PETSc error code is dropped.

Run: py -3.12 tools/lint/test_petsc_checks.py
(or py -3.12 -m pytest tools/lint/test_petsc_checks.py)
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import petsc_checks  # noqa: E402


def names(text: str) -> list[str]:
    return [name for _, name in petsc_checks.dropped_calls(text)]


def test_statement_call_is_reported():
    assert names("void f(Vec v) {\n    VecSet(v, 0.0);\n}\n") == ["VecSet"]


def test_call_after_condition_or_else_is_reported():
    text = "void f(Vec v, bool b) {\n    if (b) VecSet(v, 0.0);\n    else VecScale(v, 2.0);\n}\n"
    assert names(text) == ["VecSet", "VecScale"]


def test_global_qualified_call_is_reported():
    assert names("void f(Mat A) { ::MatZeroEntries(A); }") == ["MatZeroEntries"]


def test_multiline_call_is_reported_at_its_first_line():
    text = "void f(Vec v) {\n    VecSetValues(v, 1, idx,\n                 vals, ADD_VALUES);\n}\n"
    assert list(petsc_checks.dropped_calls(text)) == [(2, "VecSetValues")]


def test_checked_returned_and_discarded_calls_are_not_reported():
    text = (
        "PetscErrorCode f(Vec v) {\n"
        "    FALL_N_PETSC_CHECK(VecSet(v, 0.0));\n"
        "    PetscCall(VecScale(v, 2.0));\n"
        "    static_cast<void>(VecDestroy(&v));\n"
        "    const PetscErrorCode code = VecNorm(v, NORM_2, &n);\n"
        "    if (VecCopy(v, w) != PETSC_SUCCESS) return 1;\n"
        "    return VecAXPY(v, 1.0, w);\n"
        "}\n")
    assert names(text) == []


def test_names_that_return_no_code_are_not_reported():
    text = ("void f(double x, MPI_Comm c, PetscObject o) {\n"
            "    PetscFunctionBeginUser;\n"
            "    PetscAbsReal(x);\n"
            "    PetscObjectComm(o);\n"
            "    PetscInt(x);\n"
            "}\n")
    assert names(text) == []


def test_members_comments_and_literals_are_not_reported():
    text = ("void f(Wrapper w, Wrapper* p) {\n"
            "    w.VecSet(1);\n"
            "    p->VecSet(2);\n"
            "    ns::VecSet(3);\n"
            "    // VecSet(v, 0.0);\n"
            "    const char* s = \"VecSet(v, 0.0);\";\n"
            "}\n")
    assert names(text) == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
