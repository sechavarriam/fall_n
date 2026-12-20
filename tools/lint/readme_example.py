#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that each code block of README.md that quotes an example equals its source region.

A block that quotes a source file follows a marker line in README.md,

    <!-- readme-example: examples/cube_linear/main.cpp -->

and is the fenced code block right after it. The region of the source file is the lines
between a line `// [readme-begin]` and a line `// [readme-end]`, which must appear once
each. The region is compared with the block after removing its common indentation, so the
example in the README compiles exactly as the program does.

Exit code 0 when every block equals its region, 1 otherwise (with a diff). --update rewrites
the blocks from the regions instead of checking them.

Usage
  py -3.12 tools/lint/readme_example.py [--root DIR] [--readme README.md] [--update]
"""
from __future__ import annotations

import argparse
import difflib
import pathlib
import re
import sys
import textwrap

MARKER = re.compile(r"^<!--\s*readme-example:\s*(\S+)\s*-->\s*$")
FENCE = re.compile(r"^(`{3,})")
BEGIN = "// [readme-begin]"
END = "// [readme-end]"


def region(path: pathlib.Path) -> list[str]:
    """Lines between the begin and end markers of `path`, without their common indentation."""
    lines = path.read_text(encoding="utf-8").splitlines()
    begins = [i for i, line in enumerate(lines) if line.strip() == BEGIN]
    ends = [i for i, line in enumerate(lines) if line.strip() == END]
    if len(begins) != 1 or len(ends) != 1 or ends[0] <= begins[0]:
        raise ValueError(f"{path}: expected one '{BEGIN}' line followed by one '{END}' line")
    body = "\n".join(lines[begins[0] + 1:ends[0]])
    return textwrap.dedent(body).splitlines()


def blocks(readme: list[str]):
    """Yield (source path, first line, end line) of each quoted block; the block content is
    readme[first:end]."""
    i = 0
    while i < len(readme):
        m = MARKER.match(readme[i])
        if not m:
            i += 1
            continue
        j = i + 1
        fence = FENCE.match(readme[j]) if j < len(readme) else None
        if not fence:
            raise ValueError(f"README line {i + 1}: the marker is not followed by a code fence")
        k = j + 1
        while k < len(readme) and readme[k].strip() != fence.group(1):
            k += 1
        if k == len(readme):
            raise ValueError(f"README line {j + 1}: the code fence is not closed")
        yield m.group(1), j + 1, k
        i = k + 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    # The diff holds the characters of the sources (σ, ∂); a console in a legacy code page
    # prints them escaped instead of failing.
    sys.stdout.reconfigure(errors="backslashreplace")
    root = pathlib.Path(args.root)
    readme_path = root / args.readme
    readme = readme_path.read_text(encoding="utf-8").splitlines()

    try:
        found = list(blocks(readme))
        if not found:
            raise ValueError(f"{args.readme}: no readme-example marker")
        failures = 0
        # Back to front, so that an update does not shift the blocks still to come.
        for source, first, end in reversed(found):
            expected = region(root / source)
            actual = readme[first:end]
            if actual == expected:
                print(f"{args.readme}:{first + 1}: equals the region of {source}")
                continue
            if args.update:
                readme[first:end] = expected
                print(f"{args.readme}:{first + 1}: updated from {source}")
                continue
            failures += 1
            print(f"{args.readme}:{first + 1}: differs from the region of {source}")
            sys.stdout.writelines(
                line + "\n" for line in difflib.unified_diff(
                    actual, expected, f"{args.readme} (block)", f"{source} (region)",
                    lineterm=""))
    except (OSError, ValueError) as error:
        print(error)
        return 1

    if args.update:
        readme_path.write_text("\n".join(readme) + "\n", encoding="utf-8", newline="\n")
        return 0
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
