#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0
"""Prove that a format commit changes only whitespace, or a documentation commit only comments.

Compares every C++ source (*.hh, *.h, *.cpp) of two revisions, read from git and never from
the working tree. A file passes when its text with all whitespace removed is the same in
both revisions, after setting aside the comment lines that a format commit may add:

- the SPDX header, the two comment lines with the copyright text and the licence
  identifier at the top of the file, when only the newer revision has them;
- the markers `// clang-format off` (with its reason) and `// clang-format on`.

With --comments every comment is removed as well before the comparison: line comments
(with the lines that a backslash at their end continues), block comments and documentation
comments. String, character and raw string literals are read as literals and kept as they
are, so a `//` inside a string is not a comment. A digit separator (`1'000`) does not open a
character literal.

A C++ file that only one of the revisions has also counts as differing. The other files that
changed are listed for information and do not count.

Usage
  py -3.12 tools/lint/format_equivalence.py [--comments] <base> <tip>

Prints each differing file with the first point where the texts part, then the number of
differing files. Exit code 1 when that number is not 0.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

SUFFIXES = (".hh", ".h", ".cpp")
WHITESPACE = re.compile(rb"\s+")
# The colons in brackets keep reuse from reading the pattern as the licence tags of this file.
SPDX_HEADER = re.compile(
    rb"\A//[ \t]*SPDX-FileCopyrightText[:][^\n]*\n//[ \t]*SPDX-License-Identifier[:][^\n]*\n")
MARKER = re.compile(rb"^[ \t]*//[ \t]*clang-format[ \t]+(?:off|on)\b[^\n]*$", re.M)
# Literals first, so that comment openers inside them stay put. A quote after a digit is a
# digit separator. A line comment runs on over each backslash-newline, as in translation
# phase 2.
TOKEN = re.compile(
    rb'R"(?P<d>[^()\\\s]{0,16})\((?:.|\n)*?\)(?P=d)"'
    rb'|"(?:\\.|[^"\\\n])*"'
    rb"|(?<![0-9])'(?:\\.|[^'\\\n])+'"
    rb"|(?P<comment>//(?:\\\n|[^\n])*|/\*(?:.|\n)*?\*/)")


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def tree(rev: str) -> dict[str, str]:
    """Path -> blob id of every file of rev."""
    files = {}
    for entry in git("ls-tree", "-r", "-z", rev).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        _mode, kind, blob = meta.split()
        if kind == b"blob":
            files[path.decode("utf-8")] = blob.decode("ascii")
    return files


def read_blobs(blobs: set[str]) -> dict[str, bytes]:
    """Contents of the given blobs, through one `git cat-file --batch`."""
    order = sorted(blobs)
    out = subprocess.run(["git", "cat-file", "--batch"], check=True, capture_output=True,
                         input="".join(b + "\n" for b in order).encode("ascii")).stdout
    contents, pos = {}, 0
    for blob in order:
        end = out.index(b"\n", pos)
        _id, _kind, size = out[pos:end].split()
        start = end + 1
        contents[blob] = out[start:start + int(size)]
        pos = start + int(size) + 1
    return contents


def squeeze(text: bytes) -> bytes:
    return WHITESPACE.sub(b"", MARKER.sub(b"", text))


def strip_comments(text: bytes) -> bytes:
    """text with every comment replaced by one space and every literal kept."""
    return TOKEN.sub(lambda m: b" " if m.group("comment") else m.group(0), text)


def first_difference(a: bytes, b: bytes) -> str:
    a, b = a.decode("utf-8", "replace"), b.decode("utf-8", "replace")
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    show = lambda s: s[max(0, i - 30):i + 30]
    return f"    base: ...{show(a)}...\n    tip:  ...{show(b)}..."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--comments", action="store_true",
                    help="remove comments too, to prove that a commit changes only comments")
    ap.add_argument("base")
    ap.add_argument("tip")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    base, tip = tree(args.base), tree(args.tip)
    is_cpp = lambda p: p.endswith(SUFFIXES)
    paths = sorted(p for p in base.keys() | tip.keys() if is_cpp(p))
    common = [p for p in paths if p in base and p in tip and base[p] != tip[p]]
    blobs = read_blobs({base[p] for p in common} | {tip[p] for p in common})

    differing, headers, markers = [], 0, 0
    for p in paths:
        if p not in tip:
            differing.append(f"{p}: only in {args.base}")
        elif p not in base:
            differing.append(f"{p}: only in {args.tip}")
    for p in common:
        old, new = blobs[base[p]], blobs[tip[p]]
        if args.comments:
            old, new = strip_comments(old), strip_comments(new)
        elif SPDX_HEADER.match(new) and not SPDX_HEADER.match(old):
            new = SPDX_HEADER.sub(b"", new, count=1)
            headers += 1
        markers += len(MARKER.findall(new)) - len(MARKER.findall(old))
        a, b = squeeze(old), squeeze(new)
        if a != b:
            differing.append(f"{p}: differs beyond whitespace\n{first_difference(a, b)}")

    others = sorted(p for p in base.keys() | tip.keys()
                    if not is_cpp(p) and base.get(p) != tip.get(p))
    for line in differing:
        print(line)
    if args.comments:
        print(f"C++ files: {len(paths)}, changed: {len(common)}, compared without comments")
    else:
        print(f"C++ files: {len(paths)}, changed: {len(common)}, SPDX headers added: "
              f"{headers}, clang-format markers added: {markers}")
    if others:
        print(f"other files changed (not compared): {', '.join(others)}")
    print(f"differing files: {len(differing)}")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
