#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/golden/compare.py, the comparison of two golden output trees.

Run: py -3.12 tools/golden/test_compare.py
(or py -3.12 -m pytest tools/golden/test_compare.py)
"""
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

MASKS = compare.load_masks(HERE / "volatile.json")


def differences(name: str, base: str, head: str) -> list[str]:
    """Differences that the comparison reports for one file with these two contents."""
    with tempfile.TemporaryDirectory() as tmp:
        roots = [pathlib.Path(tmp) / side for side in ("base", "head")]
        for root, text in zip(roots, (base, head)):
            root.mkdir()
            (root / name).write_text(text, encoding="utf-8")
        return compare.compare_trees(*roots, MASKS).differences


def test_equal_files_give_no_difference():
    assert differences("log.txt", "a\nb\n", "a\nb\n") == []


def test_masked_wall_time_gives_no_difference():
    assert differences("junit.xml", '<t time="0.1"/>\n', '<t time="0.2"/>\n') == []


def test_every_changed_line_of_a_text_is_counted():
    found = differences("log.txt", "a\nb\nc\nd\n", "a\nB\nc\nD\n")
    assert found == ["log.txt:2: 'b' != 'B' (2 lines differ)"]


def test_an_added_line_does_not_count_the_lines_after_it():
    found = differences("log.txt", "a\nb\nc\n", "a\nnew\nb\nc\n")
    assert found == ["log.txt:2: 'b' != 'new' (1 lines differ)"]


def test_lines_added_at_the_end_are_counted():
    found = differences("log.txt", "a\n", "a\nb\nc\n")
    assert found == ["log.txt: line count 1 != 3 (2 lines differ)"]


def test_every_changed_cell_of_a_table_is_counted():
    found = differences("run.csv", "x,y\n1,2\n3,4\n", "x,y\n1,5\n6,4\n")
    assert found == ["run.csv: row 2, column y: 2 != 5 (2 cells differ)"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
