#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

r"""Check C++ comments against the comment rules (docs/dev/style.md, criterion K7).

A comment may explain why, state invariants, dimensions, preconditions and references,
justify constants, and list known limitations. It may not carry history or process:
campaign or phase codes, thesis chapters, dates, Spanish text, commented-out code,
TODO without an issue number, editorial words, retired vocabulary, process words, absolute
paths or line numbers of other files.

The rules and their cases are tested by tools/lint/test_comments.py.

A usage example inside a Doxygen `\code` ... `\endcode` block (or `@code` ... `@endcode`) is
code by intent and is not reported as commented-out code; the other rules still read it.
Vendored third-party files are skipped.

Report mode prints counts by rule and module and exits 0. --strict exits 1 on any finding.

--extra-rules FILE adds rules kept outside the repository, one per line as NAME, a tab and
a regular expression matched without regard to case. Blank lines and lines starting with
'#' are skipped.

Usage
  py -3.12 tools/lint/comments.py [--root DIR] [--paths src tests ...] [--csv out.csv]
                                  [--extra-rules FILE] [--strict]
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import re
import sys

COMMENT = re.compile(
    r'R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])+'"
    r"|(?P<line>//[^\n]*)"
    r"|(?P<block>/\*(?:.|\n)*?\*/)")

SPANISH = {"el", "la", "los", "las", "del", "que", "para", "con", "una", "por", "esta",
           "este", "como", "pero", "cuando", "donde", "sin", "sobre", "entre", "hasta",
           "desde", "porque", "tambien", "también", "aqui", "aquí", "solo", "sólo", "cada",
           "debe", "puede", "valor", "nodo", "malla", "paso", "carga", "fuerza", "esfuerzo",
           "deformacion", "deformación", "elemento", "matriz", "vector", "ecuacion",
           "ecuación", "se", "es", "lo", "al", "un", "su", "sus", "si", "no", "ya", "mas",
           "más", "y", "o", "en", "de"}
SPANISH_STRONG = {"que", "para", "con", "del", "los", "las", "una", "esta", "este", "pero",
                  "cuando", "donde", "porque", "también", "tambien", "aquí", "cada", "debe",
                  "puede", "deformación", "ecuación", "esfuerzo", "malla", "nodo"}
RULES = [
    ("CAMPAIGN", re.compile(r"\bCAMP-?F\d|\bF[1-6]\b(?![-.]\d)|\bcampa(?:ign|ña)\b", re.I)),
    ("PHASE", re.compile(r"\b(?:phase|fase|stage)\s*-?\s*\d+\b|\bPh\d\b", re.I)),
    ("THESIS", re.compile(r"\b(?:thesis|tesis|chapter|cap[íi]tulo|cap\.\s*\d|anexo|"
                          r"appendix\s+[A-Z]\d)", re.I)),
    ("DATE", re.compile(r"\b20[12]\d-[01]\d(?:-[0-3]\d)?\b|\b(?:january|february|march|april|"
                        r"june|july|august|september|october|november|december|enero|"
                        r"febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|"
                        r"noviembre|diciembre)\s+(?:\d{1,2},?\s+)?20\d\d\b", re.I)),
    ("HISTORY", re.compile(r"\b(?:legacy|previously|used to|no longer|old\s+(?:code|path|"
                           r"version|api)|new\s+(?:code|path|version|api)|now\s+(?:uses|"
                           r"returns|takes|is)|reboot|canonical|honest(?:ly)?|"
                           r"promoted|representative)\b", re.I)),
    # a version suffix (name_v2, "v2 of"), not a file extension such as the COSMOS .v2
    ("HISTORY", re.compile(r"(?:(?<![\w.])|_)v2\b")),
    # retired vocabulary of the closed list (docs/dev/style.md): the fine-scale model is "local"
    ("VOCAB", re.compile(r"\bevolvers?\b", re.I)),
    # process words and documents outside the repository
    ("PROCESS", re.compile(r"\baudit(?:s|ed|ing)?\b|\bsoftware paper\b|\bNOTES\.md\b", re.I)),
    ("TODO", re.compile(r"\b(?:TODO|FIXME|XXX|HACK)\b(?!\(#\d+\))")),
    ("PATH", re.compile(r"\b[A-Za-z]:[\\/][\w.-]+[\\/]|/home/\w+|/Users/\w+")),
    ("LINEREF", re.compile(r"\b\w+\.(?:hh|cpp|h|py|tex):\d+")),
]
# Third-party files kept in the tree as they were released, as in tools/naming/check.py.
VENDORED = frozenset({
    "tests/support/doctest.h",
})
CODE_OPEN = re.compile(r"^[\\@]code\b")
CODE_CLOSE = re.compile(r"^[\\@]endcode\b")
CODE_LINE = re.compile(r"^\s*(?:[\w:<>,\s\*&\[\]]+\s+\w+\s*(?:=|\(|\{)|\w+(?:\.|->)\w+\s*\(|"
                       r"(?:if|for|while|return|auto|const|std::)\b).*[;{}]\s*$")


def comments(text: str):
    """Yield (line_number, comment_text) for every comment, one item per source line."""
    for m in COMMENT.finditer(text):
        body = m.group("line") or m.group("block")
        if not body:
            continue
        start = text.count("\n", 0, m.start()) + 1
        for k, line in enumerate(body.split("\n")):
            line = re.sub(r"^\s*(?:///?<?|/\*\*?|\*/?|!)\s?", "", line).rstrip("*/ ").strip()
            if line:
                yield start + k, line


def is_spanish(line: str) -> bool:
    words = re.findall(r"[a-záéíóúñü]+", line.lower())
    if len(words) < 4:
        return False
    hits = sum(w in SPANISH for w in words)
    strong = sum(w in SPANISH_STRONG for w in words)
    return strong >= 1 and hits / len(words) >= 0.3 or bool(re.search(r"[ñáéíóú]", line)) \
        and hits >= 2


def module_of(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] == "src" and len(parts) > 2:
        return "src/" + parts[1]
    return parts[0] if len(parts) > 1 else "root"


def read_rules(path: str) -> list[tuple[str, re.Pattern]]:
    rules = []
    for n, raw in enumerate(pathlib.Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        name, sep, pattern = raw.partition("\t")
        if not sep or not name.strip() or not pattern:
            raise SystemExit(f"{path}:{n}: expected NAME<TAB>REGEX")
        rules.append((name.strip(), re.compile(pattern, re.I)))
    return rules


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--csv")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--extra-rules")
    args = ap.parse_args(argv)
    rules = RULES + (read_rules(args.extra_rules) if args.extra_rules else [])
    root = pathlib.Path(args.root)
    if args.paths:
        files = []
        for p in args.paths:
            q = root / p
            files += [q] if q.is_file() else sorted(q.rglob("*"))
    else:
        files = sorted(root.glob("*.cpp")) + sorted(root.glob("*.hh"))
        for d in ("src", "include", "tests", "examples", "bench", "perf"):
            if (root / d).is_dir():
                files += sorted((root / d).rglob("*"))
    files = [f for f in files if f.suffix in (".hh", ".h", ".hpp", ".cpp", ".cc")
             and f.relative_to(root).as_posix() not in VENDORED
             and not any(x in f.relative_to(root).as_posix() for x in args.exclude)]

    findings = []
    lines_total = 0
    for f in files:
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8", errors="replace")
        in_example = False
        for n, line in comments(text):
            lines_total += 1
            if CODE_OPEN.match(line):
                in_example = True
            elif CODE_CLOSE.match(line):
                in_example = False
            for rule, rx in rules:
                if rx.search(line):
                    findings.append((rel, n, rule, line[:120]))
            if is_spanish(line):
                findings.append((rel, n, "SPANISH", line[:120]))
            if CODE_LINE.match(line) and not in_example and not line.startswith(("e.g.",)):
                findings.append((rel, n, "CODE", line[:120]))

    by_rule = collections.Counter(x[2] for x in findings)
    by_module = collections.Counter(module_of(x[0]) for x in findings)
    files_hit = collections.defaultdict(set)
    for x in findings:
        files_hit[x[2]].add(x[0])
    print(f"files {len(files)}  comment lines {lines_total}  findings {len(findings)}  "
          f"files with findings {len({x[0] for x in findings})}")
    print("by rule (files):")
    for r, c in by_rule.most_common():
        print(f"  {r:9s} {c:6d}  ({len(files_hit[r])})")
    print("by module:")
    for m, c in by_module.most_common():
        print(f"  {m:28s} {c:6d}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(("path", "line", "rule", "text"))
            w.writerows(findings)
    return 1 if args.strict and findings else 0


if __name__ == "__main__":
    sys.exit(main())
