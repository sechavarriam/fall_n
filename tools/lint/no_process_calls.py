#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that the library neither reads the process environment nor ends the process.

A header under include/ takes its settings through options types and reports a failure with
an exception (include/fall_n/Error.hh), so the program that uses it decides what to read and
when to stop. A finding is a use of

- getenv, secure_getenv, _wgetenv, getenv_s, _wgetenv_s, _dupenv_s or _wdupenv_s, which read
  the environment;
- setenv, unsetenv, putenv, _putenv, _wputenv, _putenv_s or _wputenv_s, which change it;
- exit, quick_exit, _exit, _Exit or abort, which end the process.

An unqualified or a `::` name counts when an argument list follows it. A `std::` name counts
also without one, as in std::atexit(std::abort). A member (obj.abort(), ptr->exit()) or a name
of another scope (Phase::abort()) does not count. Comments and string literals are ignored.
There is no list of exceptions. Exit code 1 when there is a finding.

Usage
  py -3.12 tools/lint/no_process_calls.py [--root DIR]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from no_direct_print import SUFFIXES, blank  # noqa: E402

CALLS = [
    ("reads the environment", ("getenv", "secure_getenv", "_wgetenv", "getenv_s", "_wgetenv_s",
                               "_dupenv_s", "_wdupenv_s")),
    ("changes the environment", ("setenv", "unsetenv", "putenv", "_putenv", "_wputenv",
                                 "_putenv_s", "_wputenv_s")),
    ("ends the process", ("exit", "quick_exit", "_exit", "_Exit", "abort")),
]
RULES = [
    (kind, re.compile(r"(?<![\w.:>])(?:std\s*::\s*(?P<std>" + "|".join(names) + r")\b"
                      r"|(?:::\s*)?(?P<name>" + "|".join(names) + r")\s*\()"))
    for kind, names in CALLS
]


def process_calls(text: str) -> list[tuple[int, str, str]]:
    """(line, name, kind) of every finding in the text of a header, in the order of the lines."""
    code = blank(text)
    found = []
    for kind, rule in RULES:
        for m in rule.finditer(code):
            found.append((code.count("\n", 0, m.start()) + 1, m.group("std") or m.group("name"),
                          kind))
    return sorted(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args(argv)
    include = pathlib.Path(args.root).resolve() / "include"

    headers = sorted(p for p in include.rglob("*") if p.suffix in SUFFIXES)
    if not headers:
        print(f"no_process_calls: no header under {include}")
        return 1
    findings = 0
    for path in headers:
        rel = path.relative_to(include).as_posix()
        for line, name, kind in process_calls(path.read_text(encoding="utf-8-sig")):
            print(f"include/{rel}:{line}: {name} {kind}")
            findings += 1
    if findings:
        print(f"no_process_calls: {findings} finding(s). A header takes its settings through an "
              f"options type and throws a fall_n::Error on failure.")
        return 1
    print(f"no_process_calls: ok ({len(headers)} headers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
