#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check the length of the type chains that users write (docs/dev/style.md).

The check reads the code that a user writes or copies: the C++ files of examples/ and
tests/support/, the C++ code blocks of the Markdown pages under docs/ (fenced ```cpp and
{code-block} cpp), and the regions of tests/ that those pages show with {literalinclude}
(the regions of examples/ and tests/support/ are read with their files). In that code

  ARGS  a written template argument list holds at most 2 arguments,
  NEST  written template argument lists nest at most 2 levels,
  LEN   a written type, a qualified name with its template arguments, is at most 100
        characters, a run of white space counted as one character.

The scan is lexical. Comments, literals and preprocessor lines are skipped. A template
argument list is a `<` written right after a name, without a space, as clang-format writes
it, up to its matching `>`; a `<` after a space is a comparison. The keywords `template`
and `operator` open no argument list, so template parameter lists are not read. A list
inside the parentheses of a function type or a decltype nests in the list around it.

Exceptions are listed in tools/lint/type_chains.toml. Each `[[exception]]` names the
`rule`, the `path` (a glob on the file path) and the `text` of the written type as the check
prints it, and gives a `reason`. An exception that matches nothing is a finding too.

Exit code 1 on any finding, 0 otherwise.

Usage
  py -3.12 tools/lint/type_chains.py [--root DIR]
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys
import tomllib

MAX_ARGS = 2
MAX_NEST = 2
MAX_LEN = 100
CPP_SUFFIXES = {".cpp", ".hh", ".h", ".hpp", ".cc"}
CODE_DIRS = ("examples", "tests/support")
VENDORED = {"tests/support/doctest.h"}
EXCEPTIONS = pathlib.PurePosixPath("tools/lint/type_chains.toml")
NO_ARGUMENT_LIST = {"template", "operator"}

# Comments and literals, in the order a C++ lexer meets them; raw strings first.
SKIPPED = re.compile(
    r'(?P<raw>R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)")'
    r'|(?P<str>"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>'(?:\\.|[^'\\\n])+')"
    r"|(?P<line>//[^\n]*)"
    r"|(?P<block>/\*(?:.|\n)*?\*/)")
PREPROCESSOR = re.compile(r"(?m)^[ \t]*#.*(?:\\\n.*)*$")
TOKEN = re.compile(
    r"(?P<name>[A-Za-z_]\w*)"
    r"|(?P<number>\d[\w.']*)"
    r"|(?P<op>::|<<=|>>=|<<|>>|<=|>=|->|&&|\|\||==|!=|\.\.\.|[^\s\w])")
NAME = re.compile(r"[A-Za-z_]")
# Tokens that may stand inside a template argument list, outside parentheses, besides names
# and numbers.
INSIDE = {"::", ",", "<", ">", ">>", "*", "&", "(", ")", "[", "]", "...", "-", "+"}

FENCE_OPEN = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})\s*(?P<info>.*?)\s*$")
CPP_INFO = re.compile(r"^(?:cpp|c\+\+|\{code-block\}\s+(?:cpp|c\+\+))$")
INCLUDE_INFO = re.compile(r"^\{literalinclude\}\s+(?P<path>\S+)$")
OPTION = re.compile(r"\s*:([\w-]+):\s*(.*)$")


@dataclasses.dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    text: str
    detail: str


@dataclasses.dataclass
class Listing:
    """C++ code to check, with the file and the line where its first line stands."""
    path: str
    first_line: int
    code: str


def blank(code: str) -> str:
    """The code with comments, literals and preprocessor lines replaced by spaces.

    A literal keeps its quotes, so that it ends an argument list; line breaks stay.
    """
    def keep_lines(text: str) -> str:
        return re.sub(r"[^\n]", " ", text)

    def literal(m: re.Match) -> str:
        if m.group("line") or m.group("block"):
            return keep_lines(m.group(0))
        text = m.group(0)
        return text[0] + keep_lines(text[1:-1]) + text[-1]

    code = SKIPPED.sub(literal, code)
    return PREPROCESSOR.sub(lambda m: keep_lines(m.group(0)), code)


def tokens(code: str) -> list[tuple[str, int, int]]:
    """(text, start, end) of every token of blanked code."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(code)]


def argument_list(toks, i: int, depth: int, lists: list[tuple[int, int]]):
    """Parses the template argument list whose `<` is toks[i].

    On success appends (number of arguments, nesting level) of this list and of the nested
    ones to lists, and returns the index after the closing `>` and whether that `>` was the
    first half of a `>>`, which closes the enclosing list too. Returns None, and appends
    nothing, when the tokens do not form an argument list. Inside parentheses (a function
    type or a decltype) any token but `;`, `{` and `}` may stand.
    """
    mine: list[tuple[int, int]] = []
    commas = 0
    empty = True
    parens = 0
    j = i + 1
    while j < len(toks):
        text = toks[j][0]
        if text in (";", "{", "}"):
            return None
        if text in (">", ">>") and parens == 0:
            mine.append((0 if empty else commas + 1, depth))
            lists.extend(mine)
            return j + 1, text == ">>"
        if text == "<":
            prev_text, _, prev_end = toks[j - 1]
            if not (NAME.match(prev_text) and prev_end == toks[j][1]):
                if parens == 0:
                    return None
                j += 1
                continue
            nested = argument_list(toks, j, depth + 1, mine)
            if nested is None:
                return None
            j, pending = nested
            empty = False
            if pending:
                if parens != 0:
                    return None
                mine.append((commas + 1, depth))
                lists.extend(mine)
                return j, False
            continue
        if text == "(":
            parens += 1
        elif text == ")":
            parens -= 1
            if parens < 0:
                return None
        elif parens == 0:
            if text == ",":
                commas += 1
            elif not (re.match(r"\w", text) or text in INSIDE):
                return None
        empty = False
        j += 1
    return None


def written_types(code: str):
    """(start, end, lists) of each written type of blanked code.

    A written type is a qualified name, with the template argument list written after any of
    its parts; lists holds (number of arguments, nesting level) of each of its lists.
    """
    toks = tokens(code)
    i = 0
    while i < len(toks):
        text, start, _ = toks[i]
        if not NAME.match(text):
            i += 1
            continue
        if i > 1 and toks[i - 1][0] == "::" and not re.match(r"[\w>]", toks[i - 2][0]):
            start = toks[i - 1][1]
        lists: list[tuple[int, int]] = []
        j = i
        end = toks[j][2]
        while True:
            name = toks[j][0]
            j += 1
            if (j < len(toks) and toks[j][0] == "<" and toks[j][1] == end
                    and name not in NO_ARGUMENT_LIST):
                parsed = argument_list(toks, j, 1, lists)
                if parsed is not None:
                    j = parsed[0]
                    end = toks[j - 1][2]
            if j + 1 < len(toks) and toks[j][0] == "::" and NAME.match(toks[j + 1][0]):
                j += 1
                end = toks[j][2]
                continue
            break
        yield start, end, lists
        i = j


def check_listing(listing: Listing) -> list[Finding]:
    code = blank(listing.code)
    findings = []
    for start, end, lists in written_types(code):
        line = listing.first_line + code.count("\n", 0, start)
        text = re.sub(r"\s+", " ", listing.code[start:end])
        if lists:
            most = max(n for n, _ in lists)
            if most > MAX_ARGS:
                findings.append(Finding(listing.path, line, "ARGS", text,
                                        f"{most} template arguments in one list"))
            deepest = max(d for _, d in lists)
            if deepest > MAX_NEST:
                findings.append(Finding(listing.path, line, "NEST", text,
                                        f"argument lists nested {deepest} levels"))
        if len(text) > MAX_LEN:
            findings.append(Finding(listing.path, line, "LEN", text,
                                    f"{len(text)} characters"))
    return findings


def include_region(lines: list[str], options: dict[str, str]) -> tuple[int, list[str]]:
    """The first line number and the lines that a {literalinclude} with these options shows.

    Follows Sphinx: start-at and start-after find the first line that contains their text,
    end-at and end-before the first one after the start.
    """
    first = 0
    if "start-at" in options or "start-after" in options:
        key = "start-at" if "start-at" in options else "start-after"
        found = next((k for k, line in enumerate(lines) if options[key] in line), None)
        if found is None:
            return 0, []
        first = found if key == "start-at" else found + 1
    last = len(lines)
    if "end-at" in options or "end-before" in options:
        key = "end-at" if "end-at" in options else "end-before"
        found = next((k for k in range(first, len(lines)) if options[key] in lines[k]), None)
        if found is not None:
            last = found + 1 if key == "end-at" else found
    return first + 1, lines[first:last]


def markdown_listings(root: pathlib.Path, page: pathlib.Path) -> list[Listing]:
    """The C++ code blocks of a Markdown page and the regions of tests/ that it includes."""
    rel = page.relative_to(root).as_posix()
    lines = page.read_text(encoding="utf-8").splitlines()
    out = []
    k = 0
    while k < len(lines):
        m = FENCE_OPEN.match(lines[k])
        if not m or not m.group("info"):
            k += 1
            continue
        fence = m.group("fence")
        close = next((c for c in range(k + 1, len(lines)) if lines[c].strip() == fence),
                     len(lines))
        body = lines[k + 1:close]
        info = m.group("info")
        if CPP_INFO.match(info):
            skip = 0
            while skip < len(body) and OPTION.match(body[skip]):
                skip += 1
            out.append(Listing(rel, k + 2 + skip, "\n".join(body[skip:]) + "\n"))
        elif inc := INCLUDE_INFO.match(info):
            target = (page.parent / inc.group("path")).resolve()
            try:
                target_rel = target.relative_to(root.resolve()).as_posix()
            except ValueError:
                target_rel = ""
            options = {om.group(1): om.group(2) for om in map(OPTION.match, body) if om}
            if (target_rel.startswith("tests/") and not target_rel.startswith("tests/support/")
                    and target.suffix in CPP_SUFFIXES and target.is_file()):
                first, region = include_region(
                    target.read_text(encoding="utf-8").splitlines(), options)
                if region:
                    out.append(Listing(target_rel, first, "\n".join(region) + "\n"))
        k = close + 1
    return out


def listings(root: pathlib.Path) -> list[Listing]:
    """Every listing that the check reads."""
    out = []
    for directory in CODE_DIRS:
        for f in sorted((root / directory).rglob("*")):
            rel = f.relative_to(root).as_posix()
            if f.suffix in CPP_SUFFIXES and rel not in VENDORED and f.is_file():
                out.append(Listing(rel, 1, f.read_text(encoding="utf-8")))
    for page in sorted((root / "docs").rglob("*.md")):
        rel = page.relative_to(root).as_posix()
        if not rel.startswith(("docs/_build/", "docs/_doxygen/")):
            out.extend(markdown_listings(root, page))
    return out


def unique(findings: list[Finding]) -> list[Finding]:
    """The findings without the repeats that two listings of one region produce."""
    seen = set()
    out = []
    for f in findings:
        key = (f.path, f.line, f.rule, f.text)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    root = pathlib.Path(args.root)

    exc_path = root / EXCEPTIONS
    exceptions = []
    if exc_path.exists():
        exceptions = tomllib.loads(exc_path.read_text(encoding="utf-8")).get("exception", [])
    used = set()

    def excused(f: Finding) -> bool:
        for idx, e in enumerate(exceptions):
            if (e.get("rule") == f.rule and e.get("text") == f.text
                    and pathlib.PurePosixPath(f.path).match(e.get("path", "*"))):
                used.add(idx)
                return True
        return False

    all_listings = listings(root)
    findings = []
    types = 0
    for listing in all_listings:
        types += sum(1 for _ in written_types(blank(listing.code)))
        findings.extend(f for f in check_listing(listing) if not excused(f))
    findings = unique(findings)
    for f in findings:
        print(f"{f.path}:{f.line}: {f.rule} {f.detail}: {f.text}")
    unused = [e for idx, e in enumerate(exceptions) if idx not in used]
    for e in unused:
        print(f"{EXCEPTIONS}: unused exception {e.get('rule')} {e.get('text')!r}")
    print(f"listings {len(all_listings)}  written types {types}  findings {len(findings)}  "
          f"exceptions {len(exceptions)} ({len(unused)} unused)")
    return 1 if findings or unused else 0


if __name__ == "__main__":
    sys.exit(main())
