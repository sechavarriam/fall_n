#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that the examples and the consumer project use only the public names of the library.

An example shows what a program outside the tree can write. Two of them add a discretization
of their own, interior penalty (examples/dg_interior_penalty) and element-free Galerkin
(examples/meshfree_efg), and they hold for a user only if the library knows neither. A finding
in a source under examples/ or tests/consumer/ is

- an include of a header in a detail/ directory of fall_n;
- a name of a detail namespace, as in elem::detail::lump;
- a namespace fall_n opened to add to it. A using directive, a using declaration and a
  namespace alias open nothing.

Comments and string literals are ignored. Exit code 1 when there is a finding.

Usage
  py -3.12 tools/lint/public_names.py [--root DIR]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from no_direct_print import SUFFIXES, blank  # noqa: E402

SOURCES = set(SUFFIXES) | {".cpp"}
PLACES = ("examples", "tests/consumer")

# An include keeps its path in the original text, because blank() empties a quoted one.
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"](?P<path>fall_n/(?:[^>"]*/)?detail/[^>"]*)[>"]',
                     re.M)
DETAIL = re.compile(r"\bdetail\s*::\s*(?P<name>\w+)")
OPENED = re.compile(r"(?<!using )\bnamespace\s+fall_n(?:\s*::\s*\w+)*\s*\{")


def internal_names(text: str) -> list[tuple[int, str, str]]:
    """(line, text, kind) of every finding in a source, in the order of the lines."""
    code = blank(text)

    def line(at: int) -> int:
        return text.count("\n", 0, at) + 1

    found = [(line(m.start("path")), m["path"], "is an internal header")
             for m in INCLUDE.finditer(text) if code[m.start():m.end()].lstrip().startswith("#")]
    found += [(line(m.start()), "detail::" + m["name"], "is an internal name")
              for m in DETAIL.finditer(code)]
    found += [(line(m.start()), "namespace fall_n", "is opened to add to the library")
              for m in OPENED.finditer(code)]
    return sorted(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root).resolve()

    sources = sorted(p for place in PLACES for p in (root / place).rglob("*")
                     if p.suffix in SOURCES)
    if not sources:
        print(f"public_names: no source under {' or '.join(PLACES)} of {root}")
        return 1
    findings = 0
    for path in sources:
        rel = path.relative_to(root).as_posix()
        for at, what, kind in internal_names(path.read_text(encoding="utf-8-sig")):
            print(f"{rel}:{at}: {what} {kind}")
            findings += 1
    if findings:
        print(f"public_names: {findings} finding(s). A program outside the tree has only the "
              f"public names. Make public what the example needs, or write it in the example.")
        return 1
    print(f"public_names: ok ({len(sources)} sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
