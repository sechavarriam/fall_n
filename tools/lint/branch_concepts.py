#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that every concept that selects a branch of the library is asserted in both senses.

A branch concept is a concept of include/ that some `if constexpr` condition of include/
names. When a member it asks for changes its name, the concept becomes false and the branch
is skipped without an error, so tests/api/concepts.cpp asserts each one:

- `static_assert(!C<T>)` in tests/api/concepts.cpp, with a type that lacks the member;
- `static_assert(C<T>)` there or in a header of include/, where a law or a local model
  asserts its own concepts.

The check reads text and not types: it compares the last component of the names, so two
concepts with the same name in different namespaces count as one, and an assertion counts as
negative when a `!` stands right before the concept. Comments and literals are ignored. Exit
code 1 when a branch concept lacks a case, or when no branch concept is found.

Usage
  py -3.12 tools/lint/branch_concepts.py [--root DIR]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from no_direct_print import SUFFIXES, blank, matching  # noqa: E402

CASES = pathlib.PurePosixPath("tests/api/concepts.cpp")
CONCEPT = re.compile(r"\bconcept\s+(\w+)\s*=")
BRANCH = re.compile(r"\bif\s+constexpr\s*\(")
ASSERTION = re.compile(r"\bstatic_assert\s*\(")
# A concept applied to arguments, with the `!` that may stand before its qualified name.
USE = re.compile(r"(?P<not>!)?\s*(?<![\w:])(?:::)?(?:\w+\s*::\s*)*(?P<name>\w+)\s*<")


def arguments(code: str, opening: re.Pattern):
    """The text between the parentheses of every match of `opening`, which ends in the first."""
    for m in opening.finditer(code):
        end = matching(code, m.end() - 1, "(", ")")
        if end > 0:
            yield code[m.end():end - 1]


def cases(code: str) -> tuple[set[str], set[str]]:
    """Names that the static assertions of blanked code apply, and those they negate."""
    positive, negative = set(), set()
    for body in arguments(code, ASSERTION):
        for m in USE.finditer(body):
            (negative if m.group("not") else positive).add(m.group("name"))
    return positive, negative


def missing_cases(headers: list[str], tests: str) -> tuple[set[str], list[str], list[str]]:
    """The branch concepts of the headers, those without a positive case and those without a
    negative one, from the texts of the headers and of tests/api/concepts.cpp."""
    codes = [blank(text) for text in headers]
    declared = {name for code in codes for name in CONCEPT.findall(code)}
    branch = {m.group("name") for code in codes for condition in arguments(code, BRANCH)
              for m in USE.finditer(condition)} & declared
    positive, negative = cases(blank(tests))
    for code in codes:
        positive |= cases(code)[0]
    return branch, sorted(branch - positive), sorted(branch - negative)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root).resolve()

    headers = [p.read_text(encoding="utf-8-sig") for p in sorted((root / "include").rglob("*"))
               if p.suffix in SUFFIXES]
    branch, no_positive, no_negative = missing_cases(
        headers, (root / CASES).read_text(encoding="utf-8-sig"))
    for name in no_positive:
        print(f"{name}: no static_assert({name}<...>) in {CASES} or include/")
    for name in no_negative:
        print(f"{name}: no static_assert(!{name}<...>) in {CASES}")
    if not branch:
        print("branch_concepts: no concept in an `if constexpr` of include/")
        return 1
    if no_positive or no_negative:
        return 1
    print(f"branch_concepts: ok ({len(branch)} concepts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
