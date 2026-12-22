#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/no_process_calls.py, the check that the library leaves the environment
and the end of the process to the program.

Run: py -3.12 tools/lint/test_no_process_calls.py
(or py -3.12 -m pytest tools/lint/test_no_process_calls.py)
"""
import contextlib
import io
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import no_process_calls  # noqa: E402


def names(text: str) -> list[str]:
    return [name for _, name, _ in no_process_calls.process_calls(text)]


def run(files: dict[str, str]) -> tuple[int, str]:
    """Exit code and output of the check on a tree with these headers under include/."""
    with tempfile.TemporaryDirectory() as tmp:
        for rel, text in files.items():
            path = pathlib.Path(tmp) / "include" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = no_process_calls.main(["--root", tmp])
        return code, out.getvalue()


def test_every_listed_call_is_reported():
    for _, calls in no_process_calls.CALLS:
        for name in calls:
            assert names(f"void f() {{ {name}(x); }}") == [name], name
            assert names(f"void f() {{ ::{name} (x); }}") == [name], name
            assert names(f"void f() {{ std::{name}(x); }}") == [name], name


def test_calls_are_reported_with_their_line_and_kind():
    text = 'const char* v =\n    std::getenv("X");\nvoid f() { if (!v) exit(1); }\n'
    assert no_process_calls.process_calls(text) == [
        (2, "getenv", "reads the environment"), (3, "exit", "ends the process")]


def test_a_std_name_without_a_call_is_reported():
    assert names("void f() { std::atexit(std::abort); }") == ["abort"]


def test_members_other_scopes_and_longer_names_are_not_reported():
    text = ("void f(Phase& p, Phase* q) {\n"
            "    p.abort(); q->exit(); Phase::abort(); on_exit(1); abort_run(2);\n"
            "    int exit = 0; use(exit); std::atexit(g);\n"
            "}\n")
    assert names(text) == []


def test_comments_and_literals_are_not_reported():
    text = ('// std::exit(1)\n/* getenv("X") */\n'
            'const char* s = "abort()";\nconst char* r = R"(std::getenv("X"))";\n')
    assert names(text) == []


def test_a_finding_fails_the_check_and_a_clean_tree_passes():
    clean = "#pragma once\nint f();\n"
    code, out = run({"fall_n/a.hh": clean})
    assert code == 0 and "ok (1 headers)" in out
    code, out = run({"fall_n/a.hh": clean,
                     "fall_n/mat/b.hh": '#pragma once\ninline auto v = _putenv("A=1");\n'})
    assert code == 1
    assert "include/fall_n/mat/b.hh:2: _putenv changes the environment" in out


def test_a_tree_without_headers_fails():
    code, _ = run({})
    assert code == 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
