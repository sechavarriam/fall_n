#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

r"""Find PETSc calls whose error code is dropped.

Every PETSc function returns a PetscErrorCode. The library passes each code to
FALL_N_PETSC_CHECK (include/fall_n/petsc/check.hh), which throws petsc::Error when it is
nonzero, or returns it from a function that itself returns a PetscErrorCode, such as a callback
that PETSc calls. A call written as a statement of its own drops the code, and a failure goes
unnoticed.

The checker blanks comments and literals and finds every call of a name with a PETSc prefix
(Petsc, Vec, Mat, KSP, SNES, PC, DM, IS, TS, Tao). It reports the call when the call is a
whole expression statement: it follows `;`, `{`, `}`, `else`, a label, or the condition of
`if`, `for` or `while`, and a `;` follows it. A code that cannot be checked, in a destructor or
on an error path that must not throw, is discarded explicitly, as in
`static_cast<void>(VecDestroy(&v))`, and the checker accepts that.

Names that are not functions returning a PetscErrorCode are skipped: the PETSc macros
(PetscCall, PetscFunctionBeginUser, ...), the math helpers (PetscAbsReal, PetscSqrtReal, ...),
type names written as casts (PetscInt(n)) and PetscObjectComm. CI runs the checker on
include/ and examples/, the code that programs use and copy; the tests are not read.

Exit code 1 when a dropped code is found.

Usage
  py -3.12 tools/lint/petsc_checks.py [--root DIR] [--paths include examples]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

SUFFIXES = {".hh", ".h", ".hpp", ".cpp", ".cc"}
DEFAULT_PATHS = ("include", "examples")

# Comments and literals, in the order a C++ lexer meets them; raw strings first.
TOKEN = re.compile(
    r'(?P<raw>R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)")'
    r'|(?P<str>"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>'(?:\\.|[^'\\\n])+')"
    r"|(?P<line>//[^\n]*)"
    r"|(?P<block>/\*(?:.|\n)*?\*/)")

# A call of a PETSc name. Member calls (x.VecSet, p->VecSet) and qualified names other than
# the global one (::VecSet) are not PETSc functions.
CALL = re.compile(r"(?<![\w.>:])(?:::)?((?:Petsc|Vec|Mat|KSP|SNES|PC|DM|IS|TS|Tao)[A-Z]\w*)"
                  r"\s*\(")

# PETSc names that do not return a PetscErrorCode.
NOT_A_CODE = re.compile(
    r"^(?:\w+Type"
    r"|Petsc(?:Int|Real|Scalar|Bool|ErrorCode|MPIInt|Count|LogDouble|Complex|Fn)"
    r"|PetscFunction(?:Begin\w*|Return\w*)|PetscCall\w*|PetscCheck\w*|PetscAssert\w*"
    r"|PetscStackCall\w*|PetscDefined|PetscLikely|PetscUnlikely|PetscObjectComm"
    r"|Petsc(?:RealPart|ImaginaryPart|Conj\w*|Abs\w*|Sqrt\w*|Pow\w*|Exp\w*|Log\w*Real"
    r"|Sin\w*|Cos\w*|Tan\w*|Floor\w*|Ceil\w*|Max\w*|Min\w*|Clip\w*|Sign\w*|Cmplx\w*"
    r"|IsInfOrNan\w*|IsNan\w*|IsInf\w*|IsNormal\w*|IsCloseAtTol\w*|IsEqual\w*"
    r"|Equal\w*))$")

STATEMENT_KEYWORD = re.compile(r"\b(?:if|for|while)\s*$")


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


def closing(code: str, start: int) -> int:
    """Index of the parenthesis that closes the one at start, or -1."""
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def opening(code: str, end: int) -> int:
    """Index of the parenthesis that opens the one that closes at end, or -1."""
    depth = 0
    for i in range(end, -1, -1):
        if code[i] == ")":
            depth += 1
        elif code[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    return -1


def starts_statement(code: str, start: int) -> bool:
    """True when the text before start ends a statement, a block opening or a condition."""
    j = start - 1
    while j >= 0 and code[j].isspace():
        j -= 1
    if j < 0:
        return True
    c = code[j]
    if c in ";{}":
        return True
    if c == ":":
        return j == 0 or code[j - 1] != ":"
    if c == ")":
        k = opening(code, j)
        return k >= 0 and bool(STATEMENT_KEYWORD.search(code[:k]))
    return code[max(0, j - 3):j + 1] == "else" and (j < 4 or not code[j - 4].isalnum())


def dropped_calls(text: str):
    """Yield (line, name) for every PETSc call of text whose code is dropped."""
    code = blank(text)
    for m in CALL.finditer(code):
        name = m.group(1)
        if NOT_A_CODE.match(name):
            continue
        end = closing(code, m.end() - 1)
        if end < 0:
            continue
        k = end + 1
        while k < len(code) and code[k].isspace():
            k += 1
        if k < len(code) and code[k] == ";" and starts_statement(code, m.start()):
            yield code.count("\n", 0, m.start()) + 1, name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--paths", nargs="*", default=list(DEFAULT_PATHS))
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    files = []
    for p in args.paths:
        q = root / p
        files += [q] if q.is_file() else sorted(q.rglob("*"))
    files = [f for f in files if f.suffix in SUFFIXES]

    findings = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        for line, name in dropped_calls(f.read_text(encoding="utf-8", errors="replace")):
            findings.append((rel, line, name))
    for rel, line, name in findings:
        print(f"{rel}:{line}: the PetscErrorCode of {name} is dropped; "
              f"wrap the call in FALL_N_PETSC_CHECK")
    print(f"files {len(files)}  dropped codes {len(findings)}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
