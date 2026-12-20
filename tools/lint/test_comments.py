#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/comments.py, the comment rules of docs/dev/style.md.

Each rule has a comment it must report and one it must not. The words that a rule should
find also appear in code and in string literals, where the checker must not look.

Run: py -3.12 tools/lint/test_comments.py
(or py -3.12 -m pytest tools/lint/test_comments.py)
"""
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comments  # noqa: E402


def rules_of(line: str) -> set[str]:
    """Rules of comments.RULES that report the comment line."""
    return {name for name, rx in comments.RULES if rx.search(line)}


def test_retired_vocabulary_is_reported():
    assert "VOCAB" in rules_of("the relocated evolver converges too")
    assert "VOCAB" in rules_of("two Evolvers share one coupling list")
    assert "VOCAB" not in rules_of("the relocated local model converges too")


def test_process_words_are_reported():
    assert "PROCESS" in rules_of("the runtime audit keeps the condensed tangent")
    assert "PROCESS" in rules_of("audited by the first run")
    assert "PROCESS" in rules_of("the software paper quotes this comparison")
    assert "PROCESS" in rules_of("NOTES.md lists the values on every preset")
    assert "PROCESS" not in rules_of("the runtime check keeps the condensed tangent")
    assert "PROCESS" not in rules_of("an auditorium-free sentence about notes")


def test_existing_rules_still_report():
    assert "HISTORY" in rules_of("the canonical preset")
    assert "TODO" in rules_of("TODO: split the function")
    assert "TODO" not in rules_of("TODO(#12): split the function")


def test_only_comments_are_read():
    source = (
        "// the evolver converges\n"
        "int evolver = 0;\n"
        'const char* s = "runtime audit";\n'
        "/* NOTES.md lists it */\n")
    lines = list(comments.comments(source))
    assert [n for n, _ in lines] == [1, 4]


def test_strict_run_fails_on_a_finding():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "include").mkdir()
        (root / "include" / "a.hh").write_text("// an evolver\nint x;\n", encoding="utf-8")
        assert comments.main(["--root", tmp, "--paths", "include", "--strict"]) == 1
        (root / "include" / "a.hh").write_text("// a local model\nint x;\n", encoding="utf-8")
        assert comments.main(["--root", tmp, "--paths", "include", "--strict"]) == 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
