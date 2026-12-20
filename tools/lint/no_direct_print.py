#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that the library does not print directly to the console.

The headers under include/ report their diagnostics through fall_n::util::log
(include/fall_n/util/log.hh) and never write to the standard streams themselves. A direct
print is a use of std::cout, std::cerr, std::clog (and their wide forms), stdout or stderr,
printf, puts, putchar, vprintf, the PETSc printing functions and standard-output viewers,
or std::print / std::println whose first argument is a format string instead of a stream.

Two places may print:
- include/fall_n/util/log.hh, whose default sink writes to std::cerr;
- the printing APIs listed in tools/lint/print_api.txt, functions whose purpose is to print
  and that take an std::ostream parameter. Inside the parameter list and the body of such a
  function the standard streams are allowed, typically as the default argument
  `std::ostream& os = std::cout`. Every listed function must exist in its file, and every
  definition of it must take an std::ostream parameter.

Comments and string literals are ignored. Exit code 1 when a direct print or a stale entry of
the list is found.

Usage
  py -3.12 tools/lint/no_direct_print.py [--root DIR]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ALLOWED_FILES = {"fall_n/util/log.hh"}
API_LIST = pathlib.PurePosixPath("tools/lint/print_api.txt")
SUFFIXES = {".hh", ".h", ".hpp", ".hxx", ".ipp", ".tpp", ".inl"}

# Comments and literals, in the order a C++ lexer meets them; raw strings first.
TOKEN = re.compile(
    r'(?P<raw>R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)")'
    r'|(?P<str>"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>'(?:\\.|[^'\\\n])+')"
    r"|(?P<line>//[^\n]*)"
    r"|(?P<block>/\*(?:.|\n)*?\*/)")

PRINTS = [
    ("standard stream", re.compile(r"\bstd::w?(?:cout|cerr|clog)\b")),
    ("C standard stream", re.compile(r"(?<![\w:])(?:std::)?(?:stdout|stderr)\b")),
    ("C print function", re.compile(
        r"(?<![\w.>:])(?:std::|::)?(?:printf|puts|putchar|vprintf)\s*\(")),
    ("PETSc print function", re.compile(
        r"\bPetsc(?:Synchronized)?F?Printf\s*\(|\bPetscSynchronizedFlush\s*\(")),
    ("PETSc standard viewer", re.compile(r"\bPETSC_VIEWER_STD(?:OUT|ERR)_\w+|\bPETSC_STDOUT\b")),
]
# std::print and its relatives write to standard output when their first argument is the
# format string: a literal (which keeps its quotes after blanking) or std::runtime_format.
STD_PRINT = re.compile(r"\bstd::(?:print|println|vprint_unicode|vprint_nonunicode)\s*\(\s*")
FORMAT_FIRST = re.compile(r'"|std::runtime_format\b')
OSTREAM = re.compile(r"\bstd::(?:w|basic_)?ostream\b")


def blank(text: str) -> str:
    """Replace comments and the inside of literals by spaces, keeping lines and quotes."""
    def repl(m: re.Match) -> str:
        s = m.group(0)
        if m.group("str") or m.group("raw"):
            return '"' + "".join("\n" if c == "\n" else " " for c in s[1:-1]) + '"'
        if m.group("chr"):
            return "'" + " " * (len(s) - 2) + "'"
        return "".join("\n" if c == "\n" else " " for c in s)
    return TOKEN.sub(repl, text)


def matching(code: str, start: int, open_c: str, close_c: str) -> int:
    """Index just past the bracket that closes the one at start, or -1."""
    depth = 0
    for i in range(start, len(code)):
        if code[i] == open_c:
            depth += 1
        elif code[i] == close_c:
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def body_end(code: str, i: int) -> int:
    """End of the body of a function whose parameter list closes at i, or -1 when the text
    after the list is not a body (a call, a declaration, = default or = delete).

    Between the list and the body it skips qualifiers, noexcept(...), a trailing return type,
    a requires clause and a constructor's member initializers.
    """
    n = len(code)
    while i < n:
        c = code[i]
        if c == "(":
            i = matching(code, i, "(", ")")
            if i < 0:
                return -1
        elif c in ";=)}":
            return -1
        elif code.startswith("::", i):
            i += 2
        elif c == ":":
            i += 1
            while True:  # member initializers: name(args) or name{args}, comma separated
                j = i
                while j < n and code[j] not in "({;}":
                    j += 1
                if j >= n or code[j] in ";}":
                    return -1
                j = matching(code, j, code[j], ")" if code[j] == "(" else "}")
                if j < 0:
                    return -1
                while j < n and (code[j].isspace() or code[j] == "."):
                    j += 1
                if j < n and code[j] == ",":
                    i = j + 1
                    continue
                if j < n and code[j] == "{":
                    return matching(code, j, "{", "}")
                return -1
        elif c == "{":
            return matching(code, i, "{", "}")
        else:
            i += 1
    return -1


def api_spans(code: str, name: str):
    """Spans, from the parameter list to the end of the body, of the definitions of a function
    that take an std::ostream parameter, and the number of definitions without one."""
    spans, without = [], 0
    for m in re.finditer(r"(?<![\w~.>])" + re.escape(name) + r"\s*\(", code):
        open_paren = m.end() - 1
        close_paren = matching(code, open_paren, "(", ")")
        if close_paren < 0:
            continue
        end = body_end(code, close_paren)
        if end < 0:
            continue
        if OSTREAM.search(code, open_paren, close_paren):
            spans.append((open_paren, end))
        else:
            without += 1
    return spans, without


def read_api_list(root: pathlib.Path) -> dict[str, list[str]]:
    """Map each file under include/ to the printing APIs listed for it."""
    apis: dict[str, list[str]] = {}
    path = root / API_LIST
    if not path.exists():
        return apis
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise SystemExit(f"{API_LIST}:{n}: expected '<file under include/> <function>'")
        apis.setdefault(parts[0], []).append(parts[1])
    return apis


def direct_prints(code: str):
    """Yield (offset, kind) of every direct print in blanked code."""
    for kind, rx in PRINTS:
        for m in rx.finditer(code):
            yield m.start(), kind
    for m in STD_PRINT.finditer(code):
        if FORMAT_FIRST.match(code, m.end()):
            yield m.start(), "std::print to standard output"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root).resolve()
    include = root / "include"
    apis = read_api_list(root)

    findings: list[str] = []
    seen = set()
    for path in sorted(p for p in include.rglob("*") if p.suffix in SUFFIXES):
        rel = path.relative_to(include).as_posix()
        seen.add(rel)
        code = blank(path.read_text(encoding="utf-8-sig"))
        spans = []
        for name in apis.get(rel, []):
            found, without = api_spans(code, name)
            if not found:
                findings.append(f"{API_LIST}: {rel} {name}: no definition with an "
                                f"std::ostream parameter")
            if without:
                findings.append(f"{API_LIST}: {rel} {name}: {without} definition(s) "
                                f"without an std::ostream parameter")
            spans.extend(found)
        if rel in ALLOWED_FILES:
            continue
        for offset, kind in sorted(set(direct_prints(code))):
            if any(a <= offset < b for a, b in spans):
                continue
            line = code.count("\n", 0, offset) + 1
            findings.append(f"include/{rel}:{line}: direct print ({kind})")

    for rel in sorted(set(apis) - seen):
        findings.append(f"{API_LIST}: {rel}: no such file under include/")

    for f in findings:
        print(f)
    if findings:
        print(f"no_direct_print: {len(findings)} finding(s). The library reports through "
              f"fall_n::util::log; a function whose purpose is to print takes an "
              f"std::ostream parameter and is listed in {API_LIST}.")
        return 1
    print("no_direct_print: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
