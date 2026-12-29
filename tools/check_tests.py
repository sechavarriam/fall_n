#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Find test sources that CMake does not register and programs whose only signal is assert().

A source of tests/ that no CMake file registers is never built, so nothing it checks can fail.
Every .cpp of tests/ must be named by fall_n_test(<ns> <topic>), by fall_n_compile_fail or
fall_n_compile_pass(<ns> <case>), or by its path in a CMake file of tests/ or of cmake/.

A Release build without FALL_N_ASSERTS defines NDEBUG, which removes every assert(). A test
program that reports a failure only through assert() then passes whatever it computes, as on
the Linux lane of CI. The doctest tests report through CHECK and REQUIRE and are not affected;
the rule matters for a test with its own main() (LEGACY_MAIN in tests/CMakeLists.txt).

A test source is reported when it uses assert() and the body of its main() has no other way to
signal a failure to the process: no return of a value other than 0, no exit() with a code, no
abort(), no throw and no check macro or function (CHECK, REQUIRE, EXPECT, ASSERT_*, check).
A return inside a lambda of main() returns from the lambda, not from main(), so lambda bodies
are left out. Sources without main() are skipped.

Exit code 1 when a source is reported.

Usage
  py -3.12 tools/check_tests.py [--root DIR] [--list]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

USES_ASSERT = re.compile(r"(?<![\w:])assert\s*\(")

# Other ways for main() to report a failure.
SIGNALS = [
    (re.compile(r"\breturn\s+(?!0\s*;)"), "main returns a value other than 0"),
    (re.compile(r"\b(?:std::)?exit\s*\(\s*(?!0\s*\))"), "exit() with a code"),
    (re.compile(r"\b(?:std::)?abort\s*\("), "abort()"),
    (re.compile(r"\bthrow\b"), "throw"),
    (re.compile(r"\b(?:CHECK|EXPECT|REQUIRE|ASSERT_[A-Z]+)\w*\s*\("), "check macro"),
    (re.compile(r"\bcheck\s*\("), "check function"),
]

LAMBDA = re.compile(r"\[[^\]\[;{}]*\]\s*(?:\([^()]*\))?\s*(?:mutable\s*)?"
                    r"(?:->\s*[\w:<>,&*\s]+?)?\s*\{")
VENDORED = {"tests/support/doctest.h"}


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def block_end(src: str, open_brace: int) -> int:
    """Index of the brace that closes the one at open_brace, or len(src)."""
    depth = 0
    for i in range(open_brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(src)


def main_body(src: str) -> str:
    """Body of main() found by brace counting; empty without main()."""
    m = re.search(r"\bint\s+main\s*\([^)]*\)\s*\{", src)
    if not m:
        return ""
    start = m.end() - 1
    return src[start:block_end(src, start) + 1]


def strip_lambdas(body: str) -> str:
    """The body without the bodies of its lambdas."""
    while True:
        m = LAMBDA.search(body)
        if not m:
            return body
        end = block_end(body, m.end() - 1)
        body = body[:m.start()] + " " + body[end + 1:]


def scan(root: pathlib.Path):
    """Yield (path, number of assert() calls, signals found) for every test that uses assert()."""
    for path in sorted((root / "tests").rglob("*.cpp")):
        rel = path.relative_to(root).as_posix()
        if rel in VENDORED:
            continue
        src = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        asserts = len(USES_ASSERT.findall(src))
        if not asserts:
            continue
        body = main_body(src)
        if not body:
            continue
        body = strip_lambdas(body)
        yield rel, asserts, [why for rx, why in SIGNALS if rx.search(body)]


def registered(root: pathlib.Path) -> set[str]:
    """Paths of the sources that the CMake files name, relative to tests/ where they can be."""
    files = [*(root / "tests").rglob("CMakeLists.txt"), *(root / "cmake").rglob("*.cmake")]
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
    text = re.sub(r"#[^\n]*", "", text)
    topics = re.findall(r"\bfall_n_test\(\s*(\w+)\s+(\w+)", text)
    cases = re.findall(r"\bfall_n_compile_(?:fail|pass)\(\s*(\w+)\s+(\w+)", text)
    named = {f"{ns}/{topic}.cpp" for ns, topic in topics}
    named |= {f"{ns}/rejects/{case}.cpp" for ns, case in cases}
    return named | set(re.findall(r"[\w/]+\.cpp", text))


def unregistered(root: pathlib.Path) -> list[str]:
    """The sources of tests/ that no CMake file registers. The program of tests/consumer is a
    project of its own and names its source without the directory."""
    named = registered(root)
    return [rel for rel in sorted(p.relative_to(root / "tests").as_posix()
                                  for p in (root / "tests").rglob("*.cpp"))
            if rel not in named and not (rel.startswith("consumer/")
                                         and rel.removeprefix("consumer/") in named)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--list", action="store_true", help="also list the tests with a signal")
    args = ap.parse_args(argv)
    missing = unregistered(pathlib.Path(args.root))
    print(f"test sources that no CMake file registers: {len(missing)}")
    for rel in missing:
        print(f"  tests/{rel}")
    rows = list(scan(pathlib.Path(args.root)))
    vacuous = [r for r in rows if not r[2]]
    print(f"test programs with main() that use assert(): {len(rows)}")
    print(f"of them, without another failure signal: {len(vacuous)}")
    for rel, n, _ in vacuous:
        print(f"  {rel}: {n} assert()")
    if args.list:
        for rel, n, signals in rows:
            if signals:
                print(f"  {rel}: {n} assert(), also {', '.join(signals[:2])}")
    return 1 if vacuous or missing else 0


if __name__ == "__main__":
    sys.exit(main())
