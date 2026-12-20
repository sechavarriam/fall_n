#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

r"""Check that every bibliography key cited in a C++ comment exists in docs/references.bib.

A comment cites a work as [Key], [Key, Eq. n], [Key, Sec. s] or [KeyA; KeyB] (docs/dev/style.md,
"Documentation comments"). The check reads the comments of the C++ files, joins the lines of
each comment so that a citation may wrap, and splits every bracketed group at commas and
semicolons. A part is a key when it is one word that contains a four-digit year
(Timoshenko1921), ends in a digit after five letters (zienkiewicz1), or joins a lower-case
word and a capitalized word of four letters or more (vtkBook). Dimensions such as [F/L²] and
indices such as [i] are not keys. A key that is missing from the bibliography is reported with
its file and the first line of its comment, and the program then exits 1.

Usage
  py -3.12 tools/check_citations.py [--root DIR] [--paths include tests examples]
                                    [--bib docs/references.bib]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lint"))
from comments import VENDORED, comments  # noqa: E402

GROUP = re.compile(r"\[([^\[\]]+)\]")
WORD = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*")
KEY = re.compile(r".*(?:1[89]|20)\d\d.*|[A-Za-z]*[a-z]{5}\d|[a-z]{3,}[A-Z][a-z]{3,}")
ENTRY = re.compile(r"^@\w+\s*\{\s*([^,\s]+)\s*,", re.M)
SUFFIXES = (".hh", ".h", ".hpp", ".cpp", ".cc")


def bib_keys(path: pathlib.Path) -> set[str]:
    """Keys of the entries of a BibTeX file."""
    return set(ENTRY.findall(path.read_text(encoding="utf-8")))


def paragraphs(text: str):
    """Yield (first_line, text) for every comment, its consecutive lines joined by spaces."""
    start, lines, last = 0, [], -2
    for n, line in comments(text):
        if n != last + 1 and lines:
            yield start, " ".join(lines)
            lines = []
        if not lines:
            start = n
        lines.append(line)
        last = n
    if lines:
        yield start, " ".join(lines)


def cited_keys(text: str):
    """Yield (line, key) for every citation key in the comments of a C++ source."""
    for line, paragraph in paragraphs(text):
        for group in GROUP.findall(paragraph):
            for part in re.split(r"[;,]", group):
                part = part.strip()
                if WORD.fullmatch(part) and KEY.fullmatch(part):
                    yield line, part


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--paths", nargs="*", default=["include", "tests", "examples"])
    ap.add_argument("--bib", default="docs/references.bib")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    known = bib_keys(root / args.bib)

    missing = []
    cited = set()
    for p in args.paths:
        for f in sorted((root / p).rglob("*")):
            rel = f.relative_to(root).as_posix()
            if f.suffix not in SUFFIXES or rel in VENDORED:
                continue
            for line, key in cited_keys(f.read_text(encoding="utf-8", errors="replace")):
                cited.add(key)
                if key not in known:
                    missing.append((rel, line, key))

    for rel, line, key in missing:
        print(f"{rel}:{line}: [{key}] is not in {args.bib}")
    print(f"keys cited {len(cited)}  in the bibliography {len(known)}  "
          f"missing citations {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
