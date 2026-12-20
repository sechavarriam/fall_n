#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Compiler-guided loop of the rename tool (plan section J2, step 5).

apply.py renames a member access `x.name` only where it knows the class of x. Where several
classes declare the name and the class at the site is unknown, the site is reported as
ambiguous and left alone. This driver lets the compiler decide those sites.

Each pass
  1. puts back the pristine text of the files the previous pass touched and runs apply.py on
     the batch with --write and the positions found so far (the ambiguous sites it reports
     are kept in pass<N>/ambiguous.csv);
  2. compiles with -fsyntax-only the translation units of the compile database whose
     include closure (lexical, over the files of the tree) contains a touched file, with the
     flags of the database; -Werror is dropped, warnings are silenced;
  3. reads GCC's diagnostics that name a name of the batch
       'class X' has no member named 'old'[; did you mean 'new'?]
       'X' has no non-static data member named 'old'        (designated initializers)
       'old' is not a member of 'X' / 'old' has not been declared in 'X'
       no type named 'old' in 'X' / 'old' in 'X' does not name a type
       no matching function for call to 'X::old(...)'
       'old' was not declared in this scope / there are no arguments to 'old' that depend ...
     together with their context ("In member function", "In instantiation of" and the
     "required from" lines), so that an error inside a template body resolves to the token
     in the source; the token is found on the reported line through the column and the
     range of the caret line;
  4. keeps a site only when its token is an old name of the batch and the class named by the
     diagnostic (or, without one, the class of the enclosing member function) owns a row of
     that name, and adds it to the positions;
  5. reports the opposite failure: a site the batch renamed that now fails, for instance
     "'class C' has no member named 'new'" where C owns no row of the name. It is an error
     to fix with a scoped row and is never reverted.
The loop stops when a pass adds no position or at the pass limit. From pass 2 on, a unit is
compiled again only when a file of its include closure changed (--recheck changed), or only
when it had errors, with one last pass over the other changed units once nothing new is
found (--recheck errors, cheaper when a shared header is touched).

--fast is --recheck errors --first cover --pch src/fall_n_common_pch.hh:
  --first cover  pass 1 compiles only a few units whose include closures hold every touched
                 file (a greedy cover); the other units wait for the final pass, which
                 compiles every unit not yet compiled against the last tree, as before.
  --pch HEADER   each unit is compiled with -include HEADER through a GCC precompiled
                 header built once per set of flags and cached under <build>/naming-pch
                 (the build uses the same header as its PCH). A set of flags whose PCH does
                 not build compiles without one; a batch that touches HEADER turns it off.
Neither changes what the loop decides: the last pass still compiles every selected unit
against the final tree.

Every pass starts from the pristine tree, so the tree at the end is exactly what
apply.py --positions positions.csv makes of the parent: positions are counted in the
pristine files (path, line, column in characters) and the batch stays reproducible.

Products in the run directory (default <build>/naming-loop/<batch>)
  positions.csv       forced sites, the input of apply.py --positions (extra columns: class,
                      pass); feed it back with --positions to continue a run
  pending.csv         sites found by the last pass when the pass limit stopped the loop
  loop.log            per pass: apply summary, translation units, positions added, renamed
                      sites that fail, unresolved and not understood diagnostics; summary
  ambiguous-left.csv  sites still ambiguous, and whether a compiled unit includes the file
  pass<N>/            apply.py output, its ambiguous sites, positions used, raw diagnostics
  pristine/           original text of every touched file; --restore puts it back

Usage
  py -3.12 tools/naming/loop.py --root TREE --build BUILD --table renames.csv --batch B1
         [--paths src tests ...] [--run-dir DIR] [--max-passes 6] [-j 1]
         [--priority idle|below|normal] [--select includes|all] [--recheck changed|errors]
         [--tu-filter RE ...] [--tu-exclude RE ...] [--max-tus N] [--db-source-root DIR]
         [--compiler PATH] [--extra-flag=-DX ...] [--keep-warnings] [--timeout S]
         [--positions seed.csv] [--trust-suggestions] [--list-tus] [--requires-warn]
         [--fast] [--first all|cover] [--pch HEADER] [--allow-stale-db]
  py -3.12 tools/naming/loop.py --restore --root TREE --run-dir DIR
Start from a clean tree (the parent of the batch): the loop rewrites it in place and leaves
it in the state of the last pass. --list-tus applies once, prints the units that pass 1
would compile and restores the tree, to size the cost first. The compile database should
come from the `tooling` preset (no precompiled header). When it was generated for another
checkout, --db-source-root names that checkout's root and its paths are mapped to --root
(paths under --build are kept). The loop stops before it writes anything when a
CMakeLists.txt of the tree names a source file the database lacks (the database predates a
new unit, which the loop would then never compile); configure the build again, or pass
--allow-stale-db. Units are compiled at idle priority, one at a time by
default. The compiler must be GCC 11 or newer (-fdiagnostics-column-unit=byte); messages
are read in the C locale.
Exit status: 0 when the last pass leaves no error, 1 when errors remain, 2 on failure.

Not handled: a renamed member that a concept or a requires-expression tests (no error, a
branch flips; apply.py refuses such a batch), code the compiler never sees (templates never
instantiated, #if branches off, files no unit includes; ambiguous-left.csv tells which files
no compiled unit includes), errors inside std or other headers outside the tree (reported),
a namespace entity whose row moves it to another namespace (needs a qualified spelling,
reported), and inherited members: a site whose class derives from an owner is reported
unless --trust-suggestions accepts GCC's "did you mean" or a scoped row names the class.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import csv
import dataclasses
import difflib
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import apply  # noqa: E402

POSITION_FIELDS = ["path", "line", "column", "old", "new", "class", "pass"]


# --- names and classes ------------------------------------------------------------------

def split_top(s: str, sep: str) -> list[str]:
    """Split at `sep` outside <...>, (...) and [...]."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch in "<([":
            depth += 1
        elif ch in ">)]" and depth:
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append("".join(cur))
            cur, i = [], i + len(sep)
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def strip_targs(s: str) -> str:
    """ns::A<B<int>, 3>::C -> ns::A::C"""
    out, depth = [], 0
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return "".join(out)


CV_KEYS = re.compile(r"\b(?:const|volatile|class|struct|union|enum|typename)\b\s*")


def class_name(text: str) -> str:
    """'const struct fall_n::A<3>' -> 'fall_n::A'"""
    t = CV_KEYS.sub("", strip_targs(text or "")).strip().rstrip("*& ").strip()
    return t[2:] if t.startswith("::") else t


def same_class(diag_cls: str, spec: str) -> bool:
    """The class of a diagnostic matches a row scope: equal leaves, and equal qualifiers as
    far as both spell them."""
    a = [p for p in class_name(diag_cls).split("::") if p]
    b = [p for p in class_name(spec).split("::") if p]
    if not a or not b:
        return False
    k = min(len(a), len(b))
    return a[-k:] == b[-k:]


class RowIndex:
    """The rows of a batch, by old name."""

    def __init__(self, rows):
        self.rows = rows
        self.by_old = collections.defaultdict(list)
        self.renamed = collections.defaultdict(set)   # old class leaf -> its new names
        for r in rows:
            self.by_old[r.old].append(r)
            if r.kind in ("type", "alias", "enum") and r.new_leaf != r.old:
                self.renamed[r.old].add(r.new)

    @staticmethod
    def spec(r) -> str:
        for prefix in ("class:", "enum:", "file:"):
            if r.scope.startswith(prefix):
                return r.scope[len(prefix):]
        return r.scope

    def owns(self, cls: str, spec: str) -> bool:
        """The class of a diagnostic is the row's class, under its old name or under the
        new name this batch gives it (GCC reports the renamed class)."""
        if same_class(cls, spec):
            return True
        leaf = spec.rsplit("::", 1)[-1]
        return any(same_class(cls, new) for new in self.renamed.get(leaf, ()))

    def owner_row(self, name: str, cls: str | None):
        """The row of `name` whose class (or namespace) is `cls`."""
        if not cls:
            return None
        rows = self.by_old.get(name, [])
        for r in rows:
            if r.kind in apply.MEMBER_KINDS and self.owns(cls, self.spec(r)):
                return r
        for r in rows:
            if r.kind in apply.NAMESPACE_KINDS and r.scope and same_class(cls, r.scope):
                return r
        return None

    def owners(self, name: str) -> list[str]:
        return sorted({self.spec(r) or "(global)" for r in self.by_old.get(name, [])})

    @staticmethod
    def replacement(r) -> str | None:
        """The text that replaces the token at a forced site, or None when one token is not
        enough (a namespace entity that changes namespace needs a qualified spelling)."""
        if r.kind in apply.MEMBER_KINDS:
            return r.new_leaf
        if r.kind in apply.NAMESPACE_KINDS and r.new_ns == r.scope:
            return r.new_leaf
        return None


# --- GCC diagnostics ---------------------------------------------------------------------

FILE = r"(?P<file>(?:[A-Za-z]:)?[^:\n]+?)"
RE_DIAG = re.compile(FILE + r":(?P<line>\d+):(?:(?P<col>\d+):)? "
                     r"(?P<sev>fatal error|error|warning|note): (?P<msg>.*)$")
RE_CTX = re.compile(FILE + r": (?P<ctx>In .+|At global scope):$")
RE_FRAME = re.compile(FILE + r":(?P<line>\d+):(?:(?P<col>\d+):)?\s+"
                      r"(?P<what>(?:recursively )?required (?:from|by) .*|in requirements.*"
                      r"|in .*expansion of .*)$")
RE_INCL = re.compile(r"^(?:In file included|\s+) from .+:\d+[:,]$")
RE_SRC = re.compile(r"^ *(?P<num>\d+) \|(?: (?P<text>.*))?$")
RE_GUTTER = re.compile(r"^ +\|(?: (?P<text>.*))?$")
RE_OPTION = re.compile(r"\s*\[-[A-Za-z][\w=+-]*\]$")


@dataclasses.dataclass
class Frame:
    file: str
    line: int
    col: int
    what: str


@dataclasses.dataclass
class Diagnostic:
    file: str
    line: int
    col: int
    severity: str
    message: str
    context: str = ""
    chain: list = dataclasses.field(default_factory=list)      # Frame, outermost last
    excerpt: list = dataclasses.field(default_factory=list)    # (line number | None, text)
    notes: list = dataclasses.field(default_factory=list)      # Frame(what=message)

    def caret_pair(self):
        """(source text, caret text) of the excerpt for the reported line, if printed."""
        for k, (num, text) in enumerate(self.excerpt):
            if num == self.line and k + 1 < len(self.excerpt):
                nxt_num, caret = self.excerpt[k + 1]
                if nxt_num is None and re.search(r"[~^]", caret):
                    return text, caret
        return None


def normalize_quotes(s: str) -> str:
    return s.replace("‘", "'").replace("’", "'")


def parse_gcc(text: str) -> list[Diagnostic]:
    """Group GCC's text output into errors with their context, excerpt and notes."""
    diags: list[Diagnostic] = []
    context, chain = "", []
    cur, target = None, None          # current error; what the next excerpt lines belong to
    for raw in text.splitlines():
        line = normalize_quotes(raw.rstrip("\r"))
        m = RE_SRC.match(line)
        if m and target is not None:
            if target == "error":
                cur.excerpt.append((int(m["num"]), m["text"] or ""))
            continue
        m = RE_GUTTER.match(line)
        if m and target is not None:
            if target == "error":
                cur.excerpt.append((None, m["text"] or ""))
            continue
        if RE_INCL.match(line):
            target = None
            continue
        m = RE_CTX.match(line)
        if m:
            context, chain, cur, target = m["ctx"], [], None, None
            continue
        m = RE_FRAME.match(line)
        if m:
            chain.append(Frame(m["file"], int(m["line"]), int(m["col"] or 0), m["what"]))
            target = "frame"
            continue
        m = RE_DIAG.match(line)
        if m:
            sev, msg = m["sev"], RE_OPTION.sub("", m["msg"])
            if sev in ("error", "fatal error"):
                cur = Diagnostic(m["file"], int(m["line"]), int(m["col"] or 0), sev, msg,
                                 context, list(chain))
                diags.append(cur)
                target = "error"
            elif sev == "note" and cur is not None:
                cur.notes.append(Frame(m["file"], int(m["line"]), int(m["col"] or 0), msg))
                target = "note"
            else:
                cur, target = None, None
            continue
        target = None
    return diags


OPT_AKA = r"(?: \{aka '(?P<aka>[^']+)'\})?"
OPT_SUGG = r"(?:; did you mean '(?P<sugg>[^']+)'\?)?"
PATTERNS = [
    ("member", re.compile(r"^'(?P<cls>[^']+)'" + OPT_AKA +
                          r" has no member named '(?P<name>\w+)'" + OPT_SUGG)),
    ("designated", re.compile(r"^'(?P<cls>[^']+)'" + OPT_AKA +
                              r" has no non-static data member named '(?P<name>\w+)'")),
    ("not_member", re.compile(r"^'(?P<name>\w+)(?:<[^']*>)?' is not a member of "
                              r"'(?P<cls>[^']+)'" +
                              OPT_AKA + OPT_SUGG)),
    ("not_declared_in", re.compile(r"^'(?P<name>\w+)' has not been declared in "
                                   r"'(?P<cls>[^']+)'" + OPT_AKA)),
    ("no_type", re.compile(r"^no type named '(?P<name>\w+)' in '(?P<cls>[^']+)'" + OPT_AKA)),
    ("not_type", re.compile(r"^'(?P<name>\w+)' in '(?P<cls>[^']+)'" + OPT_AKA +
                            r" does not name a type")),
    ("no_match", re.compile(r"^no matching function for call to '(?P<call>.+)'$")),
    ("undeclared", re.compile(r"^'(?P<name>\w+)' was not declared in this scope" + OPT_SUGG)),
    ("no_args", re.compile(r"^there are no arguments to '(?P<name>\w+)' that depend on a "
                           r"template parameter")),
]


@dataclasses.dataclass
class Match:
    kind: str
    name: str
    cls: str | None        # class or namespace named by the message (aka resolved)
    sugg: str | None


def split_call(call: str):
    """'ns::C<int>::fresh<double>(int, int) const' -> ('ns::C<int>', 'fresh')"""
    depth, head = 0, call
    for i, ch in enumerate(call):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif ch == "(" and depth == 0:
            head = call[:i]
            break
    head = head.strip()
    if head.endswith(">"):
        depth, k = 0, len(head) - 1
        while k >= 0:
            depth += {">": 1, "<": -1}.get(head[k], 0)
            if depth == 0:
                break
            k -= 1
        head = head[:k]
    parts = split_top(head, "::")
    name = parts[-1].strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        return None, None
    return ("::".join(parts[:-1]) or None), name


def match_message(msg: str) -> Match | None:
    for kind, rx in PATTERNS:
        m = rx.match(msg)
        if not m:
            continue
        g = m.groupdict()
        if kind == "no_match":
            cls, name = split_call(g["call"])
            if not name:
                return None
            return Match(kind, name, cls, None)
        cls = g.get("aka") or g.get("cls")
        return Match(kind, g["name"], cls, g.get("sugg"))
    return None


CTX_SIG = re.compile(r"^In (?P<what>instantiation of|member function|static member function|"
                     r"constructor|destructor|copy constructor|move constructor|"
                     r"substitution of|function) '(?P<sig>.+)'$")


def context_class(ctx: str) -> str | None:
    """Class of the member function (or class template instantiation) a context names."""
    m = CTX_SIG.match(ctx or "")
    if not m or m["what"] == "function":
        return None
    sig = re.sub(r"\s*\[with .*\]$", "", m["sig"])
    depth, head = 0, None
    for i, ch in enumerate(sig):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif ch == "(" and depth == 0:
            head = sig[:i]
            break
    if head is None:                                   # a class template instantiation
        return class_name(sig) or None
    words = split_top(head.strip(), " ")
    quals = split_top(words[-1], "::")
    if len(quals) < 2:
        return None
    return class_name(quals[-2]) or None


# --- files, columns and the pristine map --------------------------------------------------

def byte_to_char_col(line: str, byte_col: int) -> int:
    if byte_col <= 1:
        return 1
    return len(line.encode("utf-8")[: byte_col - 1].decode("utf-8", "ignore")) + 1


def display_spans(line: str):
    """(start, end) display columns of each character, tabs to stops of 8 as GCC prints."""
    spans, d = [], 1
    for ch in line:
        if ch == "\t":
            w = 8 - (d - 1) % 8
        else:
            w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        spans.append((d, d + w))
        d += w
    return spans


def caret_range(line: str, pair):
    """Character range (start, end, caret) on `line` of the caret line of an excerpt, or
    None when the excerpt does not show this line."""
    src, caret = pair
    line = line.rstrip("\r")
    spans = display_spans(line)
    shown = "".join(" " * (e - s) if ch == "\t" else ch for ch, (s, e) in zip(line, spans))
    if shown.rstrip() != src.rstrip():
        return None
    marks = [i + 1 for i, ch in enumerate(caret) if ch in "~^"]
    if not marks:
        return None

    def char_at(d):
        for k, (s, e) in enumerate(spans):
            if s <= d < e:
                return k + 1
        return len(line) + 1
    hat = caret.find("^")
    return char_at(marks[0]), char_at(marks[-1]), char_at(hat + 1 if hat >= 0 else marks[0])


class FileText:
    """A file's text with its code identifiers indexed by line (1-based character columns)."""

    def __init__(self, text: str):
        self.text = text
        self.lines = text.split("\n")
        self._ids = None

    def line(self, n: int) -> str:
        return self.lines[n - 1] if 1 <= n <= len(self.lines) else ""

    def ids_on(self, n: int) -> list[tuple[int, str]]:
        if self._ids is None:
            starts = [0]
            for ln in self.lines[:-1]:
                starts.append(starts[-1] + len(ln) + 1)
            self._ids = collections.defaultdict(list)
            for t in apply.tokenize(self.text):
                if t.kind == "id":
                    self._ids[t.line].append((t.start - starts[t.line - 1] + 1, t.text))
        return self._ids.get(n, [])

    def token_at(self, n: int, col: int) -> str | None:
        for c, t in self.ids_on(n):
            if c == col:
                return t
        return None


def pick(cols: list[int], col: int) -> int:
    """The candidate nearest to the caret, from the left first: GCC puts the caret of a
    failed call on its '(' and that of a designated initializer on the closing brace."""
    left = [c for c in cols if c <= col]
    return max(left) if left else min(cols)


def locate(ft: FileText, line: int, byte_col: int, name: str, pair=None,
           designated=False):
    """(line, column) of the token `name` a diagnostic points at, or None."""
    text = ft.line(line)
    col = byte_to_char_col(text, byte_col)
    cands = [c for c, t in ft.ids_on(line) if t == name]
    for c in cands:
        if c <= col < c + len(name):
            return line, c
    if cands and pair:
        rng = caret_range(text, pair)
        if rng:
            inside = [c for c in cands if c <= rng[1] and c + len(name) > rng[0]]
            if inside:
                return line, pick(inside, rng[2])
    if cands:
        return line, pick(cands, col)
    if designated:                    # `.name = v` of a braced list closed on a later line
        for n in range(line - 1, max(0, line - 300), -1):
            for c, t in reversed(ft.ids_on(n)):
                if t == name and ft.line(n)[: c - 1].rstrip().endswith("."):
                    return n, c
    return None


TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\s+|\S")


def align_offset(a: str, b: str, off: int):
    """Map a character offset of `b` to `a`, two texts that differ by token replacements.
    Returns (offset in a, replaced, text of a that was replaced)."""
    if a == b:
        return off, False, None
    ta = [(m.start(), m.group()) for m in TOKEN_RE.finditer(a)]
    tb = [(m.start(), m.group()) for m in TOKEN_RE.finditer(b)]
    starts = [s for s, _ in tb]
    j = max(0, bisect.bisect_right(starts, off) - 1)
    sm = difflib.SequenceMatcher(None, [t for _, t in ta], [t for _, t in tb], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if j1 <= j < j2:
            if tag == "equal":
                i = i1 + (j - j1)
                return ta[i][0] + (off - tb[j][0]), False, None
            start = ta[i1][0] if i1 < len(ta) else len(a)
            return start, True, "".join(t for _, t in ta[i1:i2])
    return off, False, None


class PositionMap:
    """Maps positions of the renamed text of a file back to its pristine text."""

    def __init__(self, pristine: str, current: str):
        self.a = pristine.split("\n")
        self.b = current.split("\n")
        self._ops = None

    def to_pristine(self, line: int, col: int):
        """(line, column, replaced, replaced text) in the pristine text."""
        if len(self.a) == len(self.b):
            off, rep, txt = align_offset(self.a[line - 1], self.b[line - 1], col - 1)
            return line, off + 1, rep, txt
        if self._ops is None:
            self._ops = difflib.SequenceMatcher(None, self.a, self.b,
                                                autojunk=False).get_opcodes()
        for tag, i1, i2, j1, j2 in self._ops:
            if not j1 <= line - 1 < j2:
                continue
            if tag == "equal":
                return i1 + (line - 1 - j1) + 1, col, False, None
            if i2 - i1 == j2 - j1:
                k = i1 + (line - 1 - j1)
                off, rep, txt = align_offset(self.a[k], self.b[line - 1], col - 1)
                return k + 1, off + 1, rep, txt
            ablk, bblk = "\n".join(self.a[i1:i2]), "\n".join(self.b[j1:j2])
            boff = sum(len(x) + 1 for x in self.b[j1:line - 1]) + col - 1
            aoff, rep, txt = align_offset(ablk, bblk, boff)
            nl = ablk.rfind("\n", 0, aoff)
            return i1 + ablk.count("\n", 0, aoff) + 1, aoff - nl, rep, txt
        return line, col, False, None


# --- compile database and include closure -------------------------------------------------

def split_windows(cmd: str) -> list[str]:
    """Split a command line with the rules of the Microsoft C runtime (CMake on Windows)."""
    args, cur, have, inq, i, n = [], [], False, False, 0, len(cmd)
    while i < n:
        c = cmd[i]
        if c == "\\":
            j = i
            while j < n and cmd[j] == "\\":
                j += 1
            k = j - i
            if j < n and cmd[j] == '"':
                cur.append("\\" * (k // 2))
                if k % 2:
                    cur.append('"')
                    j += 1
            else:
                cur.append("\\" * k)
            i, have = j, True
            continue
        if c == '"':
            if inq and i + 1 < n and cmd[i + 1] == '"':
                cur.append('"')
                i += 2
                continue
            inq, have, i = not inq, True, i + 1
            continue
        if c in " \t" and not inq:
            if have:
                args.append("".join(cur))
                cur, have = [], False
            i += 1
            continue
        cur.append(c)
        have, i = True, i + 1
    if have:
        args.append("".join(cur))
    return args


def split_command(cmd: str) -> list[str]:
    if os.name == "nt":
        return split_windows(cmd)
    import shlex
    return shlex.split(cmd)


def norm(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


class PathMapper:
    """Rewrites the source root of a compile database generated for another checkout."""

    def __init__(self, db_root, root, build):
        self.rx = None
        if not db_root or norm(db_root) == norm(root):
            return
        src = str(db_root).replace("\\", "/").rstrip("/")
        pat = re.escape(src).replace("/", r"[\\/]")
        b = norm(build)
        if b.startswith(norm(db_root) + os.sep):
            rel = os.path.relpath(str(build), str(db_root)).replace("\\", "/")
            pat += r"(?![\\/]" + re.escape(rel).replace("/", r"[\\/]") + r"(?:[\\/]|$))"
        self.rx = re.compile(pat + r"(?=[\\/\"']|$)", re.I if os.name == "nt" else 0)
        self.to = str(root).replace("\\", "/")

    def __call__(self, s: str) -> str:
        return self.rx.sub(lambda m: self.to, s) if self.rx else s


@dataclasses.dataclass
class TU:
    rel: str
    file: str
    directory: str
    args: list


def load_database(build: pathlib.Path, canon, mapper, root) -> list[TU]:
    with open(build / "compile_commands.json", encoding="utf-8") as fh:
        entries = json.load(fh)
    tus = {}
    for e in entries:
        directory = mapper(e["directory"])
        args = [mapper(a) for a in (e["arguments"] if "arguments" in e
                                    else split_command(e["command"]))]
        f = pathlib.Path(mapper(e["file"]))
        if not f.is_absolute():
            f = pathlib.Path(directory) / f
        rel = canon.rel(f)
        if rel is None or rel in tus:
            continue
        tus[rel] = TU(rel, str(f), directory, args)
    return [tus[k] for k in sorted(tus)]


CMAKE_SOURCE = re.compile(r"[\w./-]+\.(?:cpp|cc|cxx)\b")


def cmake_sources(root: pathlib.Path, rels) -> set[str]:
    """Source files of the tree that some CMakeLists.txt names, as tree-relative paths.

    A name counts when it is a path from the root or from the folder of its CMakeLists.txt.
    Folders whose name starts with "build" or "." are skipped."""
    known = set(rels)
    found = set()
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not (d.startswith("build") or d.startswith("."))]
        if "CMakeLists.txt" not in names:
            continue
        here = pathlib.Path(folder)
        base = here.relative_to(root).as_posix()
        text = (here / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"#[^\n]*", "", text)
        for tok in CMAKE_SOURCE.findall(text):
            for cand in (tok, tok if base == "." else f"{base}/{tok}"):
                c = os.path.normpath(cand).replace(os.sep, "/")
                if c in known:
                    found.add(c)
                    break
    return found


class Canon:
    """Relative paths of the tree in the spelling apply.py uses."""

    def __init__(self, root: pathlib.Path, rels):
        self.root = root
        self.roots = sorted({norm(root), norm(os.path.realpath(root))})
        self.known = {os.path.normcase(r.replace("/", os.sep)): r for r in rels}
        self._memo = {}

    def rel(self, p) -> str | None:
        key = str(p)
        if key not in self._memo:
            self._memo[key] = self._rel(key)
        return self._memo[key]

    def _rel(self, p: str) -> str | None:
        for spelled in (os.path.normpath(p), os.path.realpath(p)):
            a = os.path.normcase(spelled)
            for r in self.roots:
                if a.startswith(r + os.sep):
                    tail = a[len(r) + 1:]
                    return self.known.get(tail, spelled[len(r) + 1:].replace("\\", "/"))
        return None


RE_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^>"\n]+)[>"]', re.M)


class IncludeGraph:
    def __init__(self, root: pathlib.Path, canon: Canon, texts: dict):
        self.root, self.canon, self.texts = root, canon, texts
        self._isfile, self._edges, self._closure = {}, {}, {}

    def isfile(self, p: str) -> bool:
        if p not in self._isfile:
            self._isfile[p] = os.path.isfile(p)
        return self._isfile[p]

    @staticmethod
    def search_path(tu: TU):
        quote, angle, system, after, forced = [], [], [], [], []
        args, i = tu.args, 0
        flags = {"-I": angle, "-iquote": quote, "-isystem": system, "-idirafter": after,
                 "-include": forced}
        while i < len(args):
            a = args[i]
            for flag, dest in flags.items():
                if a == flag and i + 1 < len(args):
                    dest.append(args[i + 1])
                    i += 1
                    break
                if flag == "-I" and a.startswith("-I") and len(a) > 2:
                    dest.append(a[2:])
                    break
            i += 1
        absolute = lambda ds: tuple(os.path.normpath(os.path.join(tu.directory, d)) for d in ds)
        return (absolute(quote), absolute(angle + system + after)), absolute(forced)

    def text(self, rel: str) -> str:
        if rel not in self.texts:
            try:
                self.texts[rel] = (self.root / rel).read_text(encoding="utf-8",
                                                              errors="replace")
            except OSError:
                self.texts[rel] = ""
        return self.texts[rel]

    def edges(self, rel: str, sp) -> list[str]:
        key = (rel, sp)
        if key not in self._edges:
            here = os.path.dirname(os.path.join(str(self.root), rel))
            out = []
            for kind, name in RE_INCLUDE.findall(self.text(rel)):
                dirs = ((here,) + sp[0] + sp[1]) if kind == '"' else sp[1]
                for d in dirs:
                    cand = os.path.normpath(os.path.join(d, name.strip()))
                    if self.isfile(cand):
                        r = self.canon.rel(cand)
                        if r is not None:
                            out.append(r)
                        break
            self._edges[key] = out
        return self._edges[key]

    def closure(self, tu: TU) -> frozenset:
        if tu.rel not in self._closure:
            sp, forced = self.search_path(tu)
            seen, todo = set(), [tu.rel] + [r for r in map(self.canon.rel, forced) if r]
            while todo:
                r = todo.pop()
                if r in seen:
                    continue
                seen.add(r)
                todo += self.edges(r, sp)
            self._closure[tu.rel] = frozenset(seen)
        return self._closure[tu.rel]


DROP_WITH_VALUE = {"-o", "-MF", "-MT", "-MQ"}
DROP = {"-c", "-MD", "-MMD", "-MP", "-Winvalid-pch", "-fsyntax-only", "-Werror"}
DROP_PREFIX = ("-Werror=", "-fdiagnostics-color", "-fmax-errors", "-fdiagnostics-format",
               "-ftemplate-backtrace-limit", "-fdiagnostics-column-unit")
SYNTAX_FLAGS = ["-fsyntax-only", "-fdiagnostics-color=never", "-fdiagnostics-urls=never",
                "-fdiagnostics-column-unit=byte", "-ftemplate-backtrace-limit=0",
                "-fmax-errors=0"]


def syntax_command(tu: TU, compiler=None, keep_warnings=False, extra=()) -> list[str]:
    out, i = [compiler or tu.args[0]], 1
    while i < len(tu.args):
        a = tu.args[i]
        if a in DROP_WITH_VALUE:
            i += 2
            continue
        if a not in DROP and not a.startswith(DROP_PREFIX):
            out.append(a)
        i += 1
    out += SYNTAX_FLAGS + ([] if keep_warnings else ["-w"]) + list(extra)
    return out


PRIORITY_NT = {"idle": 0x00000040, "below": 0x00004000, "normal": 0x00000020}
NICE = {"idle": 19, "below": 10, "normal": 0}
CREATE_NO_WINDOW = 0x08000000


def compile_env(compiler: str, tmp: pathlib.Path) -> dict:
    env = dict(os.environ)
    exe = shutil.which(compiler) or compiler
    cdir = os.path.dirname(exe)
    if cdir:
        env["PATH"] = cdir + os.pathsep + env.get("PATH", "")
    env.update(LC_ALL="C", LANG="C", LANGUAGE="C")
    if os.name == "nt":                    # a POSIX TEMP breaks the MinGW driver silently
        env["TMP"] = env["TEMP"] = env["TMPDIR"] = str(tmp)
    return env


def run_compiler(args, cwd, env, priority, timeout):
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = PRIORITY_NT[priority] | CREATE_NO_WINDOW
    elif NICE[priority]:
        kw["preexec_fn"] = lambda: os.nice(NICE[priority])
    try:
        p = subprocess.run(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout or None, **kw)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:
        return None, (e.output or b"").decode("utf-8", "replace") + "\n[loop] timeout\n"
    except OSError as e:
        return None, f"[loop] cannot run the compiler: {e}\n"


# --- classification -------------------------------------------------------------------------

@dataclasses.dataclass
class Finding:
    kind: str              # position | misrenamed | unresolved | other
    tu: str
    diag: Diagnostic
    rel: str | None = None
    line: int = 0          # pristine coordinates (those of positions.csv)
    col: int = 0
    cur: tuple = ()        # (line, column) of the token in the renamed tree
    old: str = ""
    new: str = ""
    cls: str = ""
    reason: str = ""

    def where(self):
        """Where to look in the renamed tree."""
        if self.rel and self.cur:
            return f"{self.rel}:{self.cur[0]}:{self.cur[1]}"
        if self.rel:
            return f"{self.rel}:{self.line}"
        return f"{self.diag.file}:{self.diag.line}:{self.diag.col}"


class Classifier:
    def __init__(self, idx: RowIndex, canon: Canon, pristine: dict, files: set,
                 trust_suggestions=False):
        self.idx, self.canon, self.pristine = idx, canon, pristine
        self.files, self.trust = files, trust_suggestions
        self.current, self.maps, self.ptext = {}, {}, {}
        self.new_names = {r.new_leaf for r in idx.rows}

    def reset(self):
        self.current.clear()
        self.maps.clear()

    def _current(self, rel):
        if rel not in self.current:
            data = (self.canon.root / rel).read_bytes()
            self.current[rel] = FileText(data.decode("utf-8", "replace"))
        return self.current[rel]

    def _pristine(self, rel):
        if rel not in self.ptext:
            data = self.pristine.get(rel)
            if data is None:
                data = (self.canon.root / rel).read_bytes()
            self.ptext[rel] = FileText(data.decode("utf-8", "replace"))
        return self.ptext[rel]

    def _map(self, rel):
        if rel not in self.maps:
            self.maps[rel] = PositionMap(self._pristine(rel).text, self._current(rel).text)
        return self.maps[rel]

    def _rel(self, file: str, tu: TU):
        p = pathlib.Path(file)
        return self.canon.rel(p if p.is_absolute() else pathlib.Path(tu.directory) / p)

    def classify(self, d: Diagnostic, tu: TU) -> Finding:
        f = Finding("other", tu.rel, d)
        m = match_message(d.message)
        if not m:
            return f
        if m.name not in self.idx.by_old and m.name not in self.new_names:
            return f
        rel = self._rel(d.file, tu)
        f.old, f.cls = m.name, class_name(m.cls) if m.cls else ""
        if m.kind in ("undeclared", "no_args") and not f.cls:
            f.cls = context_class(d.context) or ""
        if rel is None:
            inside = [fr for fr in d.chain if self._rel(fr.file, tu) is not None]
            f.kind = "unresolved"
            f.reason = (f"error inside {d.file}, outside the tree" +
                        (f"; required from {inside[0].file}:{inside[0].line}" if inside else ""))
            return f
        f.rel, f.line = rel, d.line
        if rel not in self.files:
            f.kind, f.reason = "unresolved", "file outside the paths of the batch"
            return f
        ft = self._current(rel)
        hit = locate(ft, d.line, d.col, m.name, d.caret_pair(), m.kind == "designated")
        if not hit:
            f.kind, f.reason = "unresolved", f"no token '{m.name}' at the reported place"
            return f
        pl, pc, replaced, was = self._map(rel).to_pristine(*hit)
        f.line, f.col, f.cur = pl, pc, hit
        if replaced:
            old = (re.findall(r"[A-Za-z_]\w*", was or "") or [m.name])[-1]
            f.old, f.new = old, m.name
            row = self.idx.owner_row(old, f.cls)
            if row is not None and row.new_leaf == m.name:
                f.kind = "unresolved"
                f.reason = (f"renamed site fails for the owner {f.cls}: is the declaration "
                            f"of {old} in {f.cls} renamed, or does {m.name} capture another "
                            f"overload?")
            else:
                f.kind = "misrenamed"
                f.reason = (f"'{m.name}' (from '{old}') fails for {f.cls or 'an unknown class'}"
                            f", which owns no row of '{old}' (owners: "
                            f"{', '.join(self.idx.owners(old))}); fix with a scoped row")
            return f
        if m.name not in self.idx.by_old:
            f.kind = "other"
            return f
        row = self.idx.owner_row(m.name, f.cls)
        how = ""
        if row is None and m.sugg and self.trust:
            leaf = m.sugg.rsplit("::", 1)[-1]
            cands = [r for r in self.idx.by_old[m.name] if r.new_leaf == leaf]
            if len({r.new_leaf for r in cands}) == 1:
                row, how = cands[0], f" (GCC suggests '{m.sugg}')"
        if row is None:
            f.kind = "unresolved"
            f.reason = (f"{f.cls or 'the class is unknown'}"
                        f"{' owns no row of' if f.cls else ' for'} '{m.name}' (owners: "
                        f"{', '.join(self.idx.owners(m.name))})"
                        f"{'; GCC suggests ' + repr(m.sugg) if m.sugg else ''}"
                        f"; a derived class or an alias needs a scoped row")
            return f
        new = RowIndex.replacement(row)
        if new is None:
            f.kind = "unresolved"
            f.reason = f"row {row.id} moves '{m.name}' to {row.new}; needs a qualified spelling"
            return f
        tok = self._pristine(rel).token_at(pl, pc)
        if tok != m.name:
            f.kind = "unresolved"
            f.reason = f"pristine token at the place is {tok!r}, not '{m.name}'"
            return f
        f.kind, f.new = "position", new
        f.cls = f.cls or RowIndex.spec(row)
        f.reason = f"row {row.id}{how}"
        return f


# --- the loop -------------------------------------------------------------------------------

class Log:
    def __init__(self, path: pathlib.Path, echo=False):
        self.path, self.echo = path, echo
        path.write_text("", encoding="utf-8")

    def __call__(self, line="", show=False):
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
        if show or self.echo:
            print(line, flush=True)


def read_positions(path, root=None) -> dict:
    """Positions of a CSV, keyed by (path, line, column), column 0 for a whole line.

    Two line-level positions of one line with different old names would share a key, so
    they become column-level positions, one per code token of each old name on that line
    of the file under `root` as it is before the batch.
    """
    out, lines = {}, collections.defaultdict(list)
    with open(path, encoding="utf-8", newline="") as fh:
        for p in csv.DictReader(fh):
            col = int(p["column"]) if (p.get("column") or "").strip() else 0
            entry = {"old": p["old"], "new": p["new"], "class": p.get("class") or "",
                     "pass": p.get("pass") or "seed"}
            if col:
                out[(p["path"], int(p["line"]), col)] = entry
            else:
                lines[(p["path"], int(p["line"]))].append(entry)
    texts = {}
    for (rel, line), entries in lines.items():
        if len({e["old"] for e in entries}) == 1:
            out[(rel, line, 0)] = entries[-1]
            continue
        if root is None:
            raise SystemExit(f"{path}: {rel}:{line} has line-level positions for several "
                             f"names; the loop needs the source root to place them")
        if rel not in texts:
            texts[rel] = (pathlib.Path(root) / rel).read_text(encoding="utf-8",
                                                               errors="replace")
        text = texts[rel]
        start = 0 if line == 1 else [m.end() for m in re.finditer("\n", text)][line - 2]
        by_old = {e["old"]: e for e in entries}
        for tok in apply.tokenize(text):
            if tok.line == line and tok.kind == "id" and tok.text in by_old:
                out[(rel, line, tok.start - start + 1)] = by_old[tok.text]
    return out


def write_positions(path, positions: dict):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(POSITION_FIELDS)
        for (rel, line, col) in sorted(positions):
            p = positions[(rel, line, col)]
            w.writerow([rel, line, col or "", p["old"], p["new"], p["class"], p["pass"]])


def restore(root: pathlib.Path, run_dir: pathlib.Path) -> int:
    pdir = run_dir / "pristine"
    if not pdir.is_dir():
        print(f"nothing to restore in {pdir}")
        return 2
    files = sorted(p for p in pdir.rglob("*") if p.is_file())
    for p in files:
        shutil.copyfile(p, root / p.relative_to(pdir))
    shutil.rmtree(pdir)
    print(f"restored {len(files)} files under {root}")
    return 0


def run_apply(args, root, table, positions_csv, ambiguous_csv):
    cmd = [sys.executable, str(HERE / "apply.py"), "--root", str(root), "--table", str(table),
           "--batch", args.batch, "--write", "--positions", str(positions_csv),
           "--ambiguous-out", str(ambiguous_csv)]
    if args.paths:
        cmd += ["--paths", *args.paths]
    if args.requires_warn:
        cmd.append("--requires-warn")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def read_ambiguous(path) -> list[tuple]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return [(r["path"], int(r["line"]), int(r["column"]), r["old"])
                for r in csv.DictReader(fh)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="source tree the batch is applied to")
    ap.add_argument("--build", help="build directory with compile_commands.json")
    ap.add_argument("--table", default="tools/naming/renames.csv",
                    help="rename table (relative paths are taken from the root)")
    ap.add_argument("--batch")
    ap.add_argument("--paths", nargs="*", help="passed to apply.py")
    ap.add_argument("--run-dir")
    ap.add_argument("--max-passes", type=int, default=6)
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("--priority", choices=sorted(PRIORITY_NT), default="idle")
    ap.add_argument("--select", choices=("includes", "all"), default="includes",
                    help="units whose include closure has a touched file, or every unit")
    ap.add_argument("--recheck", choices=("changed", "errors"), default="changed",
                    help="after pass 1 compile every unit whose files changed (changed), or "
                         "only units with errors and one final check of the rest (errors)")
    ap.add_argument("--first", choices=("all", "cover"), default="all",
                    help="with --recheck errors: pass 1 compiles every unit (all) or a cover "
                         "of the touched files (cover); the last pass compiles the rest")
    ap.add_argument("--pch", help="header compiled as a GCC PCH per set of flags and "
                                  "force-included in every unit (relative to --root)")
    ap.add_argument("--fast", action="store_true",
                    help="--recheck errors --first cover --pch src/fall_n_common_pch.hh")
    ap.add_argument("--tu-filter", action="append", default=[],
                    help="keep units whose relative path matches (re.search)")
    ap.add_argument("--tu-exclude", action="append", default=[])
    ap.add_argument("--max-tus", type=int, default=0)
    ap.add_argument("--db-source-root", help="source root the database was generated for")
    ap.add_argument("--compiler", help="compiler to use instead of the database's")
    ap.add_argument("--extra-flag", action="append", default=[])
    ap.add_argument("--keep-warnings", action="store_true")
    ap.add_argument("--requires-warn", action="store_true",
                    help="passed to apply.py: requires-expressions that name a renamed member "
                         "are warnings; only with a branch census before and after the batch")
    ap.add_argument("--timeout", type=float, default=0, help="seconds per unit, 0 = none")
    ap.add_argument("--positions", help="seed positions (a positions.csv of an earlier run)")
    ap.add_argument("--trust-suggestions", action="store_true",
                    help="accept a site whose class owns no row when GCC suggests the new name")
    ap.add_argument("--allow-stale-db", action="store_true",
                    help="run even when a CMakeLists.txt names sources the database lacks")
    ap.add_argument("--list-tus", action="store_true",
                    help="apply once, list the units that would be compiled, restore, stop")
    ap.add_argument("--restore", action="store_true",
                    help="put back the pristine files saved in the run directory")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.fast:
        args.recheck, args.first = "errors", "cover"
        args.pch = args.pch or "src/fall_n_common_pch.hh"
    if args.first == "cover" and args.recheck != "errors":
        ap.error("--first cover needs --recheck errors (the last pass compiles the rest)")

    root = pathlib.Path(args.root).resolve()
    if args.restore:
        if not args.run_dir:
            ap.error("--restore needs --run-dir")
        return restore(root, pathlib.Path(args.run_dir).resolve())
    if not args.build or not args.batch:
        ap.error("--build and --batch are required")
    build = pathlib.Path(args.build).resolve()
    table = pathlib.Path(args.table)
    table = table if table.is_absolute() else root / table
    run_dir = pathlib.Path(args.run_dir).resolve() if args.run_dir else \
        build / "naming-loop" / args.batch
    run_dir.mkdir(parents=True, exist_ok=True)
    pristine_dir = run_dir / "pristine"
    if pristine_dir.exists() and any(pristine_dir.rglob("*")):
        print(f"{pristine_dir} holds the pristine files of an earlier run: restore them with "
              f"--restore (or remove the folder if the tree is already clean)")
        return 2
    rows = apply.load_rows(table, args.batch)
    if not rows:
        print(f"no rows for batch {args.batch} in {table}")
        return 2
    idx = RowIndex(rows)
    positions = read_positions(args.positions, root) if args.positions else {}
    for old in sorted(run_dir.glob("pass*")):              # products of an earlier run
        if old.is_dir() and re.fullmatch(r"pass\d+", old.name):
            shutil.rmtree(old)
    for name in ("pending.csv", "ambiguous-left.csv"):
        (run_dir / name).unlink(missing_ok=True)

    t0 = time.time()
    log = Log(run_dir / "loop.log", args.verbose)
    files = apply.source_files(root, args.paths)
    rels = [f.relative_to(root).as_posix() for f in files]
    pristine = {r: f.read_bytes() for r, f in zip(rels, files)}
    canon = Canon(root, rels)
    tus = load_database(build, canon, PathMapper(args.db_source_root, root, build), root)
    missing = sorted(cmake_sources(root, rels) - {t.rel for t in tus})
    if missing and not args.allow_stale_db:
        print(f"the compile database of {build} lacks {len(missing)} source files that a "
              f"CMakeLists.txt names; configure it again (cmake -S {root} -B {build}) or pass "
              f"--allow-stale-db. Missing:")
        for rel in missing:
            print(f"  {rel}")
        return 2
    texts = {r: b.decode("utf-8", "replace") for r, b in pristine.items()}
    graph = IncludeGraph(root, canon, texts)
    classifier = Classifier(idx, canon, pristine, set(rels), args.trust_suggestions)

    log(f"loop: batch {args.batch}, {len(rows)} rows, table {table.name}", show=True)
    log(f"root {root}")
    log(f"compile database: {len(tus)} units under the root")
    log(f"seed positions: {len(positions)}")

    try:
        return run_passes(args, root, table, run_dir, log, t0, rels, pristine, tus, graph,
                          classifier, positions)
    except KeyboardInterrupt:
        print(f"\ninterrupted: the tree holds the last pass; put the pristine files back with\n"
              f"  py -3.12 {pathlib.Path(__file__).name} --restore --root {root} "
              f"--run-dir {run_dir}")
        return 2


def cover_units(units, graph, touched) -> list:
    """A few units whose include closures together hold every touched file (greedy set
    cover, deterministic: ties go to the unit with the smaller closure, then by path)."""
    remaining, chosen = set(touched), []
    pool = sorted(units, key=lambda t: t.rel)
    hold = {t.rel: graph.closure(t) & remaining for t in pool}
    while remaining:
        best = max(pool, key=lambda t: (len(hold[t.rel] & remaining),
                                        -len(graph.closure(t))))
        gain = hold[best.rel] & remaining
        if not gain:
            break                                  # files that no unit includes
        chosen.append(best)
        remaining -= gain
    return chosen


class Pch:
    """GCC precompiled headers of one header, one per set of compile flags, cached across
    runs under `cache` (key: compiler, flags, working directory and the header's text)."""

    def __init__(self, header: pathlib.Path, cache: pathlib.Path):
        self.header, self.cache = header, cache
        self.text = header.read_bytes()
        self.built = self.reused = self.failed = 0

    @staticmethod
    def flags(t: TU, cmd: list[str]) -> list[str]:
        src = os.path.normcase(os.path.normpath(os.path.join(t.directory, t.file)))
        return [a for a in cmd if a != "-fsyntax-only" and
                os.path.normcase(os.path.normpath(os.path.join(t.directory, a))) != src]

    def key(self, t: TU, cmd: list[str]) -> str:
        h = hashlib.sha1()
        for part in [t.directory, *self.flags(t, cmd)]:
            h.update(part.encode() + b"\0")
        h.update(self.text)
        return h.hexdigest()[:16]

    def prepare(self, jobs, command, env, priority, workers) -> dict:
        """Builds the missing PCHs of the units in `jobs`; returns unit -> extra flags."""
        by_key = {}
        for t, _ in jobs:
            by_key.setdefault(self.key(t, command(t)), t)
        todo = []
        for k, t in by_key.items():
            d = self.cache / k
            if (d / "pch.hh.gch").exists():
                self.reused += 1
            elif (d / "failed").exists():
                self.failed += 1
            else:
                todo.append((k, t))

        def build(item):
            k, t = item
            d = self.cache / k
            d.mkdir(parents=True, exist_ok=True)
            (d / "pch.hh").write_text(f'#include "{self.header.as_posix()}"\n',
                                      encoding="utf-8", newline="\n")
            args = self.flags(t, command(t)) + ["-x", "c++-header", str(d / "pch.hh"),
                                                "-o", str(d / "pch.hh.gch.tmp")]
            rc, out = run_compiler(args, t.directory, env, priority, 0)
            if rc == 0 and (d / "pch.hh.gch.tmp").exists():
                os.replace(d / "pch.hh.gch.tmp", d / "pch.hh.gch")
                return True
            (d / "failed").write_text(out, encoding="utf-8", newline="\n")
            return False

        if todo:
            with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as pool:
                for ok in pool.map(build, todo):
                    if ok:
                        self.built += 1
                    else:
                        self.failed += 1
        extra = {}
        for t, _ in jobs:
            d = self.cache / self.key(t, command(t))
            if (d / "pch.hh.gch").exists():
                extra[t.rel] = ["-include", str(d / "pch.hh")]
        return extra


def select_units(args, tus, graph, touched_all):
    if args.select == "all":
        selected = list(tus)
    else:
        selected = [t for t in tus if graph.closure(t) & touched_all]
    if args.tu_filter:
        filters = [re.compile(x) for x in args.tu_filter]
        selected = [t for t in selected if any(x.search(t.rel) for x in filters)]
    excludes = [re.compile(x) for x in args.tu_exclude]
    selected = [t for t in selected if not any(x.search(t.rel) for x in excludes)]
    return selected[: args.max_tus] if args.max_tus else selected


def run_passes(args, root, table, run_dir, log, t0, rels, pristine, tus, graph, classifier,
               positions) -> int:
    pristine_dir = run_dir / "pristine"
    tmp = run_dir / "tmp"
    tmp.mkdir(exist_ok=True)
    touched_prev: set[str] = set()
    touched_all: set[str] = set()
    results = {}            # unit -> (fingerprint, rc, output) of its last compile
    produced = set()        # units whose diagnostics gave a position in the last pass
    findings: list[Finding] = []
    selected: list[TU] = []
    stale: list = []
    pending: dict = {}
    verify = False          # --recheck errors: the next pass compiles every stale unit
    pch, pch_rel = None, None
    if args.pch:
        header = (root / args.pch).resolve()
        if header.exists():
            pch_rel = header.relative_to(root.resolve()).as_posix()
            pch = Pch(header, pathlib.Path(args.build).resolve() / "naming-pch")
        else:
            log(f"pch: {args.pch} not found under the root; compiling without it", show=True)
    done, failed, passes = False, False, 0
    for n in range(1, args.max_passes + 1):
        passes = n
        pdir = run_dir / f"pass{n}"
        pdir.mkdir(exist_ok=True)
        for rel in sorted(touched_prev):                       # back to the parent
            (root / rel).write_bytes(pristine[rel])
        write_positions(pdir / "positions.csv", positions)
        rc, out = run_apply(args, root, table, pdir / "positions.csv", pdir / "ambiguous.csv")
        (pdir / "apply.txt").write_text(out, encoding="utf-8", newline="\n")
        log("")
        log(f"pass {n}", show=True)
        head = next((ln for ln in out.splitlines() if ln.startswith("batch ")), out.strip())
        log(f"  apply: {head}", show=True)
        if rc != 0:
            for ln in out.splitlines()[1:]:
                log("  " + ln)
            log(f"  apply.py failed (status {rc}); nothing written, the tree is pristine",
                show=True)
            touched_prev, failed = set(), True
            break
        touched = {r for r in rels if (root / r).read_bytes() != pristine[r]}
        for rel in sorted(touched - touched_all):
            dst = pristine_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(pristine[rel])
        touched_prev = touched
        touched_all |= touched
        ambiguous = read_ambiguous(pdir / "ambiguous.csv")

        selected = select_units(args, tus, graph, touched_all)
        if args.list_tus:
            for t in selected:
                print(t.rel)
            print(f"{len(selected)} units for {len(touched)} touched files")
            for rel in sorted(touched):
                (root / rel).write_bytes(pristine[rel])
            shutil.rmtree(pristine_dir, ignore_errors=True)
            return 0

        cur_hash = {r: hashlib.sha1((root / r).read_bytes()).hexdigest() for r in touched_all}
        fps = {t.rel: hashlib.sha1("\n".join(f"{r}:{cur_hash[r]}" for r in
                                             sorted(graph.closure(t) & touched_all))
                                   .encode()).hexdigest() for t in selected}
        stale = [(t, fps[t.rel]) for t in selected
                 if t.rel not in results or results[t.rel][0] != fps[t.rel]
                 or t.rel in produced]
        if args.recheck == "errors" and n > 1 and not verify:
            jobs = [(t, fp) for t, fp in stale if t.rel in produced
                    or (t.rel in results and results[t.rel][1] != 0)]
        elif args.recheck == "errors" and n == 1 and args.first == "cover":
            keep = {t.rel for t in cover_units(selected, graph, touched_all)}
            jobs = [(t, fp) for t, fp in stale if t.rel in keep]
        else:
            jobs = stale
        log(f"  touched files {len(touched)}; units selected {len(selected)}, "
            f"compiled {len(jobs)}, reused {len(selected) - len(stale)}"
            + (f", deferred {len(stale) - len(jobs)}" if len(stale) > len(jobs) else ""),
            show=True)
        if jobs:
            compiler = args.compiler or jobs[0][0].args[0]
            env = compile_env(compiler, tmp)

            def command(t):
                return syntax_command(t, args.compiler, args.keep_warnings, args.extra_flag)

            pch_extra = {}
            if pch is not None and pch_rel not in touched_all:
                pch_extra = pch.prepare(jobs, command, env, args.priority, args.jobs)
                log(f"  pch: {len(pch_extra)} of {len(jobs)} units; flag sets built "
                    f"{pch.built}, reused {pch.reused}, failed {pch.failed}", show=True)
            elif pch is not None:
                log(f"  pch: off, the batch touches {pch_rel}", show=True)

            def work(job):
                t, _ = job
                start = time.time()
                rc_, out_ = run_compiler(command(t) + pch_extra.get(t.rel, []),
                                         t.directory, env, args.priority, args.timeout)
                return rc_, out_, time.time() - start

            ddir = pdir / "diagnostics"
            ddir.mkdir(exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(max(1, args.jobs)) as pool:
                for k, ((t, fp), (rc_, out_, secs)) in enumerate(
                        zip(jobs, pool.map(work, jobs)), start=1):
                    results[t.rel] = (fp, rc_, out_)
                    nerr = len(parse_gcc(out_))
                    print(f"  [{k}/{len(jobs)}] {t.rel}: "
                          f"{'did not run' if rc_ is None else f'{nerr} errors'} "
                          f"({secs:.1f} s)", flush=True)
                    if out_.strip():
                        (ddir / (t.rel.replace("/", "__") + ".txt")).write_text(
                            out_, encoding="utf-8", newline="\n")
                    if rc_ is None:
                        log(f"  unit {t.rel} did not compile: {out_.strip().splitlines()[-1]}")

        # --- classify the diagnostics of the units compiled against this tree ---
        classifier.reset()
        findings, seen = [], set()
        for t in selected:
            if t.rel not in results or results[t.rel][0] != fps[t.rel]:
                continue                                   # deferred: an older tree
            for d in parse_gcc(results[t.rel][2]):
                key = (d.file, d.line, d.col, d.message)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(classifier.classify(d, t))
        new_pos, by_site = {}, collections.defaultdict(list)
        for f in findings:
            if f.kind == "position":
                by_site[(f.rel, f.line, f.col)].append(f)
        for site in sorted(by_site):
            fs = by_site[site]
            news = sorted({f.new for f in fs})
            done = forced_at(positions, site, fs[0].old)
            if len(news) > 1:
                for f in fs:
                    f.kind = "unresolved"
                    f.reason = f"conflict: one site, several new names {news}"
            elif done is not None:
                for f in fs:
                    f.kind = "unresolved"
                    f.reason = ("position already forced in pass " + done["pass"] +
                                " still fails" if done["new"] == f.new else
                                f"conflict with the position forced in pass {done['pass']} "
                                f"({done['new']})")
            else:
                f = fs[0]
                new_pos[site] = {"old": f.old, "new": f.new, "class": f.cls, "pass": str(n),
                                 "tu": f.tu, "reason": f.reason}
        amb_sites = {(a[0], a[1], a[2]) for a in ambiguous}
        produced = {p["tu"] for p in new_pos.values()}
        counts = collections.Counter(f.kind for f in findings)
        log(f"  errors {len(findings)}: new positions {len(new_pos)}, renamed sites that fail "
            f"{counts['misrenamed']}, unresolved {counts['unresolved']}, not understood "
            f"{counts['other']}", show=True)
        for site, p in sorted(new_pos.items()):
            note = "" if site in amb_sites else "  [not reported ambiguous by apply.py]"
            log(f"  + {site[0]}:{site[1]}:{site[2]} {p['old']} -> {p['new']}  "
                f"(class {p['class']}, {p['reason']}; {p['tu']}){note}")
        report_findings(log, findings, positions)

        deferred = len(stale) - len(jobs)
        if not new_pos and not deferred:
            done = True
            break
        if n == args.max_passes:
            pending = new_pos
            break
        verify = not new_pos                     # nothing new: check the deferred units
        positions.update({k: {kk: v[kk] for kk in ("old", "new", "class", "pass")}
                          for k, v in new_pos.items()})

    # --- products and summary ---
    write_positions(run_dir / "positions.csv", positions)
    pend_csv = run_dir / "pending.csv"
    if pending:
        write_positions(pend_csv, {k: {kk: v[kk] for kk in ("old", "new", "class", "pass")}
                                   for k, v in pending.items()})
    elif pend_csv.exists():
        pend_csv.unlink()
    log("")
    log("summary", show=True)
    if failed:
        log("  apply.py failed; see the pass folder", show=True)
        return 2
    covered = set()
    for t in selected:
        covered |= graph.closure(t)
    last_amb = read_ambiguous(run_dir / f"pass{passes}" / "ambiguous.csv")
    with open(run_dir / "ambiguous-left.csv", "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["path", "line", "column", "old", "compiled"])
        for a in sorted(last_amb):
            w.writerow([*a, "yes" if a[0] in covered else "no"])
    unchecked_amb = sum(1 for a in last_amb if a[0] not in covered)
    unchecked_files = sorted(touched_all - covered)
    counts = collections.Counter(f.kind for f in findings)
    unchecked_units = 0 if done else len(stale) - len(jobs_of(stale, results))
    errors = counts["misrenamed"] + counts["unresolved"] + counts["other"]
    if done:
        state = "the last pass added no position" + (", errors remain" if errors else
                                                       " and left no error")
    else:
        state = (f"pass limit reached, {len(pending)} positions pending (pending.csv), "
                 f"{unchecked_units} units not checked against the last tree")
    log(f"  passes {passes}: {state}", show=True)
    log(f"  positions {len(positions)} (positions.csv)", show=True)
    log(f"  remaining errors: renamed sites that fail {counts['misrenamed']}, unresolved "
        f"{counts['unresolved']}, not understood {counts['other']}", show=True)
    log(f"  ambiguous sites left {len(last_amb)}, {unchecked_amb} in files no compiled unit "
        f"includes (ambiguous-left.csv)", show=True)
    if unchecked_files:
        log(f"  touched files no compiled unit includes: {len(unchecked_files)}", show=True)
        for rel in unchecked_files:
            log(f"    {rel}")
    for kind, mark in (("misrenamed", "!"), ("unresolved", "?")):
        shown = sorted({(f.where(), f.old, f.reason) for f in findings if f.kind == kind})
        for where, old, reason in shown[:30]:
            print(f"  {mark} {where} {old}: {reason}")
        if len(shown) > 30:
            print(f"  {mark} ... {len(shown) - 30} more in the log")
    print(f"  ({time.time() - t0:.0f} s; log in {run_dir / 'loop.log'})")
    return 0 if done and not errors else 1


def jobs_of(stale, results):
    """The stale units that were compiled against the last tree."""
    return [(t, fp) for t, fp in stale if t.rel in results and results[t.rel][0] == fp]


def forced_at(positions: dict, site: tuple, old: str):
    """The position that forces `site` (exactly, or by a line-level seed), if any."""
    p = positions.get(site)
    if p is None:
        p = positions.get((site[0], site[1], 0))
    return p if p is not None and p["old"] == old else None


def report_findings(log, findings, positions):
    shown = set()
    for f in findings:
        if f.kind == "position":
            continue
        key = (f.kind, f.where(), f.reason, f.diag.message)
        if key in shown:
            continue
        shown.add(key)
        if f.kind == "misrenamed":
            forced = forced_at(positions, (f.rel, f.line, f.col), f.old)
            extra = (f"; forced in pass {forced['pass']} for class {forced['class']}"
                     if forced else "")
            log(f"  ! {f.where()} {f.reason}{extra}  [{f.tu}]")
        elif f.kind == "unresolved":
            log(f"  ? {f.where()} {f.old}: {f.reason}  [{f.tu}]")
        else:
            log(f"  ~ {f.diag.file}:{f.diag.line}:{f.diag.col}: {f.diag.message}  [{f.tu}]")


if __name__ == "__main__":
    sys.exit(main())
