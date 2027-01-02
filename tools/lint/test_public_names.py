#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/public_names.py, the check that an example uses only public names.

Run: py -3.12 tools/lint/test_public_names.py
(or py -3.12 -m pytest tools/lint/test_public_names.py)
"""
import contextlib
import io
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import public_names  # noqa: E402


def found(text: str) -> list[tuple[int, str]]:
    return [(line, what) for line, what, _ in public_names.internal_names(text)]


def run(files: dict[str, str]) -> tuple[int, str]:
    """Exit code and output of the check on a tree with these files."""
    with tempfile.TemporaryDirectory() as tmp:
        for rel, text in files.items():
            path = pathlib.Path(tmp) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = public_names.main(["--root", tmp])
        return code, out.getvalue()


def test_an_internal_header_is_reported():
    assert found("#include <fall_n/Model.hh>\n#include <fall_n/elem/detail/lump.hh>\n") == [
        (2, "fall_n/elem/detail/lump.hh")]
    assert found('  # include "fall_n/detail/x.hh"\n') == [(1, "fall_n/detail/x.hh")]


def test_an_internal_name_is_reported():
    assert found("int a;\nauto m = fall_n::elem::detail::lump(M, 3);\n") == [(2, "detail::lump")]


def test_the_library_namespace_cannot_be_opened():
    assert found("namespace fall_n {\nstruct A {};\n}\n") == [(1, "namespace fall_n")]
    assert found("int a;\nnamespace fall_n::elem\n{\n}\n") == [(2, "namespace fall_n")]


def test_uses_of_the_public_names_are_not_reported():
    text = ("#include <fall_n/elem/Term.hh>\n#include <vtk/detail/x.h>\n"
            "using namespace fall_n;\nusing fall_n::Model;\n"
            "namespace elem = fall_n::elem;\nnamespace efg {\nint details = 0;\n}\n"
            "namespace {\nModel<Bar>* model;\n}\n")
    assert found(text) == []


def test_comments_and_literals_are_not_reported():
    text = ("// #include <fall_n/elem/detail/lump.hh>\n/* detail::lump */\n"
            'const char* s = "namespace fall_n {";\nconst char* t = "detail::x";\n')
    assert found(text) == []


def test_a_finding_fails_the_check_and_a_clean_tree_passes():
    clean = "#include <fall_n/Model.hh>\nint main() {}\n"
    code, out = run({"examples/a/main.cpp": clean, "tests/consumer/main.cpp": clean,
                     "tests/elem/b.cpp": "using fall_n::elem::detail::lump;\n"})
    assert code == 0 and "ok (2 sources)" in out
    code, out = run({"examples/a/main.cpp": clean + "auto x = detail::y;\n"})
    assert code == 1
    assert "examples/a/main.cpp:3: detail::y is an internal name" in out


def test_a_tree_without_sources_fails():
    code, _ = run({"include/fall_n/a.hh": "#pragma once\n"})
    assert code == 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
