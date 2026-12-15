#!/usr/bin/env python3
"""Put the declarations of a wrap batch into their new namespaces (plan section J3).

A wrap batch (B1w, B2w, ...) lists entities whose namespace changes. A token substitution
cannot move a declaration into another namespace, so this tool edits the namespace blocks
of the declaring files; tools/naming/apply.py then qualifies every user with the same rows.

For each namespace block, or the file level, that declares rows of the batch:
  - when every statement of the block goes to one new namespace, the opener and the
    comment on its closing brace are rewritten in place;
  - otherwise the block is cut at statement boundaries and each run of statements that
    moves gets its own namespace block.
A statement moves with a row when it declares the row's name (class, struct, union, enum,
concept, alias, function, variable, forward declaration), when it is a deduction guide of
a moved class template, or when it defines a member of a moved class out of line. Comment
lines directly above a statement move with it.

The tool changes nothing in a file when a cut would fall inside a preprocessor conditional
that the block does not contain, when one statement would move to two namespaces, when a
new namespace does not nest in the enclosing one, or when, after the edit, a declaration
of a row is not in the row's new namespace.

The headers of the batch move declarations: the files of src/ whose row in
tools/naming/destinations.csv names one of the batch's namespaces (by default the
namespaces under fall_n:: that the rows move to; --namespaces overrides). Another file
moves them only when every name it would move is declared in that file alone (a header
that several namespaces share, such as PenaltyCoupling.hh). Otherwise a declaration with
a row's name there is another entity, for instance an overload of a customization point
such as labels(E) next to an enum of another module. A forward declaration of a class in
the row's old namespace is the same entity wherever it is, so it always moves with the
class and does not count as a declaration elsewhere.

Usage
  py -3.12 tools/naming/wrap.py --table tools/naming/renames.csv --batch B1w [--write]
         [--paths src tests ...] [--namespaces util petsc ...]
Without --write the tool reports what it would change and writes nothing.
"""
from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check import CPP_KEYWORDS  # noqa: E402
from apply import (NAMESPACE_KINDS, Row, load_rows, preprocessor_lines,  # noqa: E402
                   source_files, tokenize)

CLASS_KEYS = {"class", "struct", "union", "enum"}
SPECIFIERS = {"inline", "constexpr", "consteval", "constinit", "static", "extern", "export",
              "typename", "const", "volatile", "auto", "virtual", "explicit", "friend",
              "thread_local", "mutable", "noexcept"}


@dataclasses.dataclass
class Stmt:
    first: int                 # index into the code-token list
    last: int                  # index of the boundary token (`;` or `}`)
    start: int = 0             # first character, attached comments included
    end: int = 0               # one past the last character, end of line included
    declares: list = dataclasses.field(default_factory=list)   # (kind, name, quals)
    target: str | None = None
    block: object = None       # the nested Block when the statement is a namespace


@dataclasses.dataclass
class Block:
    path: str                  # full namespace path ("" for the file level)
    parent: str                # path of the enclosing block
    open_start: int = -1       # `namespace` keyword (-1 for the file level)
    open_end: int = -1         # one past `{`
    close_start: int = -1      # the closing `}`
    stmts: list = dataclasses.field(default_factory=list)
    outer: object = None       # the enclosing Block


# --- parsing ---------------------------------------------------------------------------

def _skip_balanced(texts, k, open_, close):
    depth = 0
    while k < len(texts):
        if texts[k] == open_:
            depth += 1
        elif texts[k] == close:
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return k


def _skip_requires(texts, k):
    """Index after the constraint expression of a requires-clause that starts at k: primary
    expressions (a parenthesized expression, or Name, ns::Name and Name<args>) joined by
    && or ||."""
    n = len(texts)
    while k < n:
        if texts[k] == "(":
            k = _skip_balanced(texts, k, "(", ")")
        elif re.match(r"[A-Za-z_]\w*$", texts[k]) and texts[k] not in CLASS_KEYS:
            k += 1
            while k + 1 < n and texts[k] == "::" and re.match(r"[A-Za-z_]\w*$", texts[k + 1]):
                k += 2
            if k < n and texts[k] == "<":
                k = _skip_balanced(texts, k, "<", ">")
        else:
            break
        if k + 1 < n and texts[k] == texts[k + 1] and texts[k] in ("&", "|"):
            k += 2                          # && or ||, which the tokenizer splits
            continue
        if k < n and texts[k] in ("&&", "||"):
            k += 1
            continue
        break
    return k


def head_info(texts):
    """What a namespace-level statement declares: list of (kind, name, qualifiers).

    `texts` are the code-token texts of the statement up to its body or its end.
    """
    k, n = 0, len(texts)
    while k < n:
        if texts[k] == "[" and k + 1 < n and texts[k + 1] == "[":
            k = _skip_balanced(texts, k, "[", "]")
        elif texts[k] == "template" and k + 1 < n and texts[k + 1] == "<":
            k = _skip_balanced(texts, k + 1, "<", ">")
        elif texts[k] == "requires":
            k = _skip_requires(texts, k + 1)
        else:
            break
    if k >= n:
        return []
    t = texts[k]
    if t == "using" and k + 2 < n and texts[k + 2] == "=":
        return [("alias", texts[k + 1], [])]
    if t == "using":
        return []
    if t == "concept" and k + 1 < n:
        return [("concept", texts[k + 1], [])]
    if t == "static_assert":
        return []
    # class-key at angle and paren depth 0
    angle = paren = 0
    j = k
    while j < n:
        x = texts[j]
        if x in ("{", ";", "=") and angle == 0 and paren == 0:
            break
        if x == "(" and angle == 0:
            break
        if x == "<":
            angle += 1
        elif x == ">" and angle:
            angle -= 1
        elif x in CLASS_KEYS and angle == 0 and paren == 0:
            m = j + 1
            if x == "enum" and m < n and texts[m] in ("class", "struct"):
                m += 1
            while m < n and texts[m] == "[" and m + 1 < n and texts[m + 1] == "[":
                m = _skip_balanced(texts, m, "[", "]")
            if m < n and re.match(r"[A-Za-z_]\w*$", texts[m]):
                return [("type", texts[m], [])]
            return []
        j += 1
    # function, deduction guide or variable: the declarator before the first `(`, or
    # before the first `=`, `{`, `[` or `;`, at angle and paren depth 0
    angle = 0
    j = k
    while j < n:
        x = texts[j]
        if x == "<" and j > 0 and re.match(r"[A-Za-z_]\w*$", texts[j - 1]):
            angle += 1
        elif x in (">", ">>") and angle:
            angle = max(0, angle - len(x))
        elif angle == 0 and x in ("(", "=", "{", "[", ";"):
            break
        j += 1
    if j == 0:
        return []
    # j == n: the head was cut at a braced initializer, `T name{...};`
    m = j - 1
    if texts[m] in (">", ">>"):
        # a partial or explicit specialization of a variable template: is_x<T<U>> = true
        depth, r = 0, m
        while r >= 0:
            depth += {">": 1, ">>": 2, "<": -1}.get(texts[r], 0)
            if depth <= 0 and texts[r] == "<":
                break
            r -= 1
        m = r - 1
    if m < 0 or not re.match(r"[A-Za-z_]\w*$", texts[m]) or texts[m] in SPECIFIERS \
            or texts[m] in CPP_KEYWORDS:
        return []                           # `requires requires(...)` is no function named requires
    name, quals = texts[m], []
    q = m
    while q >= 2 and texts[q - 1] == "::":
        q -= 2
        if texts[q] == ">":                       # Class<T>::member
            depth, r = 0, q
            while r >= 0:
                if texts[r] == ">":
                    depth += 1
                elif texts[r] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                r -= 1
            q = r - 1
        if q >= 0 and re.match(r"[A-Za-z_]\w*$", texts[q]):
            quals.insert(0, texts[q])
        else:
            break
    return [("function" if j < n and texts[j] == "(" else "variable", name, quals)]


def parse(text):
    """Namespace blocks of a file with their statements, and the code tokens."""
    toks = tokenize(text)
    pp = preprocessor_lines(text)
    code = [i for i, t in enumerate(toks)
            if t.kind in ("id", "num", "op", "other") and t.line not in pp
            and t.text != "\ufeff"]                    # a byte order mark is no code
    texts = [toks[i].text for i in code]
    file_block = Block("", "")
    blocks = [file_block]
    stack = []                 # entries: Block (namespace) or "x" (any other brace)
    stmt_first = None
    pending_ns = None
    body_open = {}             # code index of `{` -> statement first index (at ns level)
    paren = 0                  # ( and [ depth of the current namespace-level statement

    def ns_level():
        return not stack or isinstance(stack[-1], Block)

    def current():
        for e in reversed(stack):
            if isinstance(e, Block):
                return e
        return file_block

    pos = 0
    while pos < len(code):
        x = texts[pos]
        at_ns = ns_level()
        if at_ns and stmt_first is None and x not in ("}",):
            stmt_first = pos
        if x == "namespace" and at_ns and stmt_first == pos:
            k, names = pos + 1, []
            while k < len(code) and texts[k] not in ("{", ";", "="):
                if re.match(r"[A-Za-z_]\w*$", texts[k]) and texts[k] != "inline":
                    names.append(texts[k])
                k += 1
            if k < len(code) and texts[k] == "{":
                outer = current().path
                path = "::".join(p for p in (outer, "::".join(names)) if p)
                if not names:
                    path = outer + "::(anonymous)" if outer else "(anonymous)"
                pending_ns = Block(path, outer, toks[code[pos]].start, toks[code[k]].start + 1)
                pending_ns.outer = current()
                pending_ns.first_stmt = pos
                pos = k
                continue
        if at_ns and x in ("(", "["):
            paren += 1
        elif at_ns and x in (")", "]") and paren:
            paren -= 1
        if x == "{":
            if pending_ns is not None:
                stack.append(pending_ns)
                blocks.append(pending_ns)
                pending_ns = None
                stmt_first = None
                paren = 0
            elif at_ns and paren:
                stack.append(("inner", pos))         # a braced value inside ( ) or [ ]
            else:
                if at_ns:
                    body_open[pos] = stmt_first
                stack.append(("x", pos))
            pos += 1
            continue
        if x == "}":
            if not stack:
                pos += 1
                continue
            top = stack.pop()
            if isinstance(top, Block):
                if stmt_first is not None:
                    errors_at_close = Stmt(stmt_first, pos - 1)
                    top.stmts.append(errors_at_close)
                top.close_start = toks[code[pos]].start
                parent = current()
                parent.stmts.append(Stmt(top.first_stmt, pos, declares=[("namespace", top.path, [])],
                                         block=top))
                stmt_first = None
                paren = 0
                pos += 1
                continue
            if top[0] == "x" and ns_level():
                first = body_open.get(top[1], stmt_first)
                head = texts[first:top[1]]
                nxt = texts[pos + 1] if pos + 1 < len(texts) else ""
                info = head_info(head)
                kind = info[0][0] if info else ""
                if nxt == ";" or kind in ("type", "variable", "alias", "concept"):
                    pos += 1                         # the statement goes on to its `;`
                    continue
                current().stmts.append(Stmt(first, pos, declares=info))
                stmt_first = None
                paren = 0
            pos += 1
            continue
        if x == ";" and at_ns:
            first = stmt_first if stmt_first is not None else pos
            head = texts[first:pos]
            bodies = [b for b, f in body_open.items() if f == first]
            if bodies:
                head = texts[first:min(bodies)]
            current().stmts.append(Stmt(first, pos, declares=head_info(head)))
            stmt_first = None
            paren = 0
        pos += 1
    return toks, code, blocks


def attach_extents(text, toks, code, stmt):
    """Character extent of a statement with the comment lines directly above it."""
    first_tok = code[stmt.first]
    start = toks[first_tok].start
    i = first_tok - 1
    while i >= 0 and toks[i].kind in ("ws", "lc", "bc"):
        if toks[i].kind == "ws" and toks[i].text.count("\n") > 1:
            break
        if toks[i].kind in ("lc", "bc"):
            start = toks[i].start
        i -= 1
    line_start = text.rfind("\n", 0, start) + 1
    if not text[line_start:start].strip():
        start = line_start
    end = toks[code[stmt.last]].start + 1
    nl = text.find("\n", end)
    tail = text[end:nl if nl >= 0 else len(text)]
    if not tail.strip() or tail.lstrip().startswith("//"):
        end = nl + 1 if nl >= 0 else len(text)
    stmt.start, stmt.end = start, end


def pp_depth_at(text, offset):
    depth = 0
    for line in text[:offset].split("\n"):
        s = line.lstrip()
        if re.match(r"#\s*if", s):
            depth += 1
        elif re.match(r"#\s*endif", s):
            depth -= 1
    return depth


# --- planning --------------------------------------------------------------------------

def relative(target, parent):
    if not parent:
        return target
    if target.startswith(parent + "::"):
        return target[len(parent) + 2:]
    return None


def assign_targets(blocks, rows, errors, rel):
    by_name = collections.defaultdict(list)
    for r in rows:
        if r.kind in NAMESPACE_KINDS:
            by_name[r.old].append(r)
    for b in blocks:
        type_targets = {}
        for s in b.stmts:
            for kind, name, quals in s.declares:
                for r in by_name.get(name, []):
                    if r.kind == "type" and r.scope == b.path and kind == "type":
                        type_targets.setdefault(name, r.new_ns)
        for s in b.stmts:
            targets = set()
            for kind, name, quals in s.declares:
                if kind == "namespace":
                    continue
                if quals and quals[-1] in type_targets:
                    targets.add(type_targets[quals[-1]])         # out-of-line member
                    continue
                for r in by_name.get(name, []):
                    if r.scope == b.path and not quals:
                        targets.add(r.new_ns)
            if len(targets) > 1:
                errors.append(f"{rel}: one statement moves to {sorted(targets)}")
            elif targets:
                t = targets.pop()
                s.target = t if t != b.path else None


def closer_span(text, b):
    """(start, end) of a block's closing brace and a `// namespace` comment after it."""
    line_end = text.find("\n", b.close_start)
    line_end = len(text) if line_end < 0 else line_end
    tail = text[b.close_start + 1:line_end]
    if re.match(r"\s*//\s*namespace\b", tail):
        return b.close_start, line_end
    return b.close_start, b.close_start + 1


def is_class_scope(target):
    """A target whose last segment is UpperCamel names a class, not a namespace."""
    last = target.rsplit("::", 1)[-1]
    return bool(last) and last[0].isupper()


def own_name(b):
    return b.path[len(b.parent) + 2:] if b.parent else b.path


def join(a, b):
    return f"{a}::{b}" if a and b else (a or b)


class Planner:
    """Plans the edits of one file, outer blocks first, tracking where each block ends up."""

    def __init__(self, text, rel, errors, notes):
        self.text, self.rel, self.errors, self.notes = text, rel, errors, notes
        self.after = {}            # id(Block) -> namespace path after the edits
        self.parent_override = {}  # id(Block) -> namespace path of the run that holds it
        self.edited = set()        # id(Block) whose opener or closer is already edited
        self.split = set()         # id(Block) cut, dissolved or collapsed: no escape through it
        self.simple_cut = set()    # id(Block) cut into runs that each nest in its parent
        self.reopen = {}           # id(Block) -> the name its opener carries after the edits
        self.edits = []

    def parent_now(self, b):
        if id(b) in self.parent_override:
            return self.parent_override[id(b)]
        if b.outer is None:
            return ""
        return self.after.get(id(b.outer), b.outer.path)

    def plan(self, b):
        text, rel = self.text, self.rel
        if b.open_start < 0:
            cur, parent = "", ""
        else:
            parent = self.parent_now(b)
            cur = join(parent, own_name(b))
        self.after[id(b)] = cur
        for s in b.stmts:
            if s.target and is_class_scope(s.target):
                self.notes.append(f"{rel}: {', '.join(d[1] for d in s.declares)} moves into "
                                  f"class {s.target}: an interface step, left in place")
                s.target = None
            if s.target == cur:
                s.target = None
        moving = [s for s in b.stmts if s.target]
        if not moving:
            return
        targets = {s.target for s in moving}
        staying = [s for s in b.stmts if self.category(s) == "stay"]
        open_depth = pp_depth_at(text, b.open_start if b.open_start >= 0 else b.stmts[0].start)
        if b.open_start >= 0 and not staying and len(targets) == 1:
            self.move_whole(b, targets.pop(), parent)
            return
        self.cut(b, cur, parent, open_depth)

    def covered(self, b):
        """Every declaration of the block, nested blocks included, has a row to follow."""
        for s in b.stmts:
            if s.target and not is_class_scope(s.target):
                continue
            if s.block is not None and self.covered(s.block):
                continue
            if s.block is None and not s.declares:
                continue
            return False
        return True

    def category(self, s):
        """move (has a target), neutral (follows its neighbors) or stay."""
        if s.target:
            return "move"
        if s.block is not None:
            return "neutral" if self.covered(s.block) else "stay"
        return "neutral" if not s.declares else "stay"

    def move_whole(self, b, target, parent):
        text, rel = self.text, self.rel
        c0, c1 = closer_span(text, b)
        if target == parent:                       # the block dissolves into its parent
            self.edits += [(b.open_start, b.open_end, ""), (c0, c1, "")]
            self.edited.add(id(b))
            self.split.add(id(b))
            self.after[id(b)] = parent
            return
        rel_t = relative(target, parent)
        if rel_t is not None:
            self.edits.append((b.open_start, b.open_end, f"namespace {rel_t} {{"))
            if c1 > c0 + 1:
                self.edits.append((c0, c1, f"}}  // namespace {rel_t}"))
            self.edited.add(id(b))
            self.reopen[id(b)] = rel_t
            self.after[id(b)] = target
            return
        # collapse a chain of wrappers that hold nothing but the next block
        top, chain = b, [b]
        while top.outer is not None and top.outer.open_start >= 0 \
                and len(top.outer.stmts) == 1 and id(top.outer) not in self.edited:
            top = top.outer
            chain.append(top)
            rel_t = relative(target, self.parent_now(top))
            if rel_t is not None:
                a0 = top.open_start
                t0, t1 = closer_span(text, top)
                self.edits.append((a0, b.open_end, f"namespace {rel_t} {{"))
                self.edits.append((b.close_start, t1, f"}}  // namespace {rel_t}"))
                for x in chain:
                    self.edited.add(id(x))
                    self.split.add(id(x))
                    self.after[id(x)] = target
                return
        # otherwise leave the enclosing blocks for the target and come back
        self.cut(b, join(parent, own_name(b)), parent, pp_depth_at(text, b.open_start))

    def escape(self, b, target, parent):
        """Levels to close from inside `b` to reach a namespace in which `target` can be
        opened, the opener relative to it, and the blocks closed (innermost first)."""
        chain, x = [], b
        while x is not None and x.open_start >= 0:
            chain.append(x)
            x = x.outer
        for k in range(1, len(chain) + 1):
            base = parent if k == 1 else self.parent_now(chain[k - 1])
            r = relative(target, base)
            if r is not None:
                if any(id(c) in self.split and id(c) not in self.simple_cut
                       for c in chain[1:k]):
                    return None
                return k, r, chain[:k]
        return None

    def reopen_name(self, chain, i):
        """The opener that reopens chain[i] after an escape: its own name, the name it was
        rewritten to, or, for a block cut into runs, the run that holds chain[i - 1]."""
        c = chain[i]
        if i > 0 and id(c) in self.simple_cut:
            run = self.parent_override.get(id(chain[i - 1]))
            r = relative(run, self.parent_now(c)) if run is not None else None
            if r:
                return r
        return self.reopen.get(id(c), own_name(c))

    def cut(self, b, cur, parent, open_depth):
        text, rel = self.text, self.rel
        runs, pending = [], []
        for s in b.stmts:
            kind = self.category(s)
            if kind == "neutral":
                if runs:
                    runs[-1][1].append(s)
                else:
                    pending.append(s)          # joins the first run that has a target
                continue
            t = s.target if kind == "move" else cur
            if runs and runs[-1][0] == t:
                runs[-1][1].append(s)
            else:
                runs.append((t, pending + [s]))
                pending = []
        for t, stmts in runs:
            for s in stmts:
                if s.block is not None:
                    self.parent_override[id(s.block)] = t

        self.split.add(id(b))
        if b.open_start >= 0 and any(relative(t, parent) is None for t, _ in runs if t != cur):
            self.cut_escaping(b, cur, parent, open_depth, runs)
            return

        self.simple_cut.add(id(b))

        def opener(t):
            r = relative(t, parent)
            if r is None:
                self.errors.append(f"{rel}: {t} does not nest in '{parent}'")
                r = t
            return r
        for idx in range(1, len(runs)):
            prev_t, cur_t = runs[idx - 1][0], runs[idx][0]
            cut = runs[idx][1][0].start
            if pp_depth_at(text, cut) != open_depth:
                self.errors.append(f"{rel}: a cut falls inside a preprocessor conditional")
                return
            open_ = f"namespace {opener(cur_t)} {{\n\n" if cur_t else ""
            sep = (f"}}  // namespace {opener(prev_t)}\n\n" if prev_t else "") + open_
            self.edits.append((cut, cut, sep))
        first_t, last_t = runs[0][0], runs[-1][0]
        if b.open_start >= 0:
            if first_t != cur:
                self.edits.append((b.open_start, b.open_end, f"namespace {opener(first_t)} {{"))
            c0, c1 = closer_span(text, b)
            if last_t != cur and c1 > c0 + 1:
                self.edits.append((c0, c1, f"}}  // namespace {opener(last_t)}"))
            self.edited.add(id(b))
        else:
            if first_t:
                s0 = runs[0][1][0].start
                self.edits.append((s0, s0, f"namespace {first_t} {{\n\n"))
            if last_t:
                s1 = runs[-1][1][-1].end
                if pp_depth_at(text, s1) != open_depth:
                    self.errors.append(f"{rel}: a cut falls inside a preprocessor conditional")
                    return
                self.edits.append((s1, s1, f"\n}}  // namespace {last_t}\n"))


def _cut_escaping(self, b, cur, parent, open_depth, runs):
    """Cut a block whose runs go to namespaces outside its parent: each run that moves
    closes the enclosing blocks it must leave, opens its namespace, and reopens them."""
    text, rel = self.text, self.rel
    for t, stmts in runs:
        if t == cur:
            continue
        esc = self.escape(b, t, parent)
        if esc is None:
            self.errors.append(f"{rel}: {t} cannot be reached from '{cur}'")
            return
        k, r, closed = esc
        s0, s1 = stmts[0].start, stmts[-1].end
        if pp_depth_at(text, s0) != open_depth or pp_depth_at(text, s1) != open_depth:
            self.errors.append(f"{rel}: a cut falls inside a preprocessor conditional")
            return
        reopen = "".join(f"namespace {self.reopen_name(closed, i)} {{\n"
                         for i in reversed(range(len(closed))))
        self.edits.append((s0, s0, "}" * k + "\n\n" + f"namespace {r} {{\n\n"))
        self.edits.append((s1, s1, f"\n}}  // namespace {r}\n\n" + reopen + "\n"))
    self.edited.add(id(b))


Planner.cut_escaping = _cut_escaping


EMPTY_NAMESPACE = re.compile(r"namespace\s+[\w:]+\s*\{\s*\}[ \t]*(?://[^\n]*)?\n?")


def drop_empty_namespaces(old_text, new_text):
    """Remove the empty namespace blocks that the edits left behind (a run that moved out
    of the start or the end of a block). Files that already had one are left alone."""
    if EMPTY_NAMESPACE.search(old_text):
        return new_text
    while True:
        out = EMPTY_NAMESPACE.sub("", new_text)
        if out == new_text:
            return out
        new_text = out


def apply_edits(text, edits):
    edits = sorted(edits, key=lambda e: (e[0], e[1]))
    out, last = [], 0
    for a, b, s in edits:
        if a < last:
            raise ValueError("overlapping edits")
        out.append(text[last:a])
        out.append(s)
        last = b
    out.append(text[last:])
    return "".join(out)


def declaration_counts(text, rows):
    """(name, namespace path) -> number of statements of `text` that declare it."""
    toks, code, blocks = parse(text)
    wanted = {r.old for r in rows if r.kind in NAMESPACE_KINDS}
    out = collections.Counter()
    for b in blocks:
        for s in b.stmts:
            for kind, name, quals in s.declares:
                if name in wanted and kind != "namespace" and not quals:
                    out[(name, b.path)] += 1
    return out


def misplaced(old_text, new_text, rows):
    """Names whose declarations did not land where the rows send them.

    For each name, every path that a row moves away from must be empty after the edit and
    every target must hold what it held before plus what its rows moved in. Rows that go
    into a class are interface steps and are left out.
    """
    before, after = declaration_counts(old_text, rows), declaration_counts(new_text, rows)
    by_name = collections.defaultdict(list)
    for r in rows:
        if r.kind in NAMESPACE_KINDS and r.scope != r.new_ns and not is_class_scope(r.new_ns):
            by_name[r.old].append(r)
    bad = []
    for name, rs in by_name.items():
        sources = {r.scope for r in rs}
        expect = collections.Counter()
        for path in sources | {r.new_ns for r in rs}:
            expect[path] = 0 if path in sources else before[(name, path)]
        for r in rs:
            expect[r.new_ns] += before[(name, r.scope)]
        for path, n in expect.items():
            if after[(name, path)] != n:
                bad.append(f"{name}: expected {n} declarations in '{path}' after the edit, "
                           f"found {after[(name, path)]}")
    return bad


def is_forward(toks, code, s) -> bool:
    """A class, struct or union declared without a body (`template <...> class X;`)."""
    texts = [toks[code[i]].text for i in range(s.first, s.last + 1)]
    return "{" not in texts and any(t in ("class", "struct", "union") for t in texts)


def wrap_text(text, rel, rows, notes=None, forward=None):
    """Wrap one file. Returns (new_text, moved_names, errors). `forward`, when given, is
    filled with the moved names that this file only forward-declares."""
    errors = []
    notes = [] if notes is None else notes
    names = {r.old for r in rows if r.kind in NAMESPACE_KINDS}
    if not names & set(re.findall(r"[A-Za-z_]\w*", text)):
        return text, [], []
    toks, code, blocks = parse(text)
    for b in blocks:
        for s in b.stmts:
            attach_extents(text, toks, code, s)
    assign_targets(blocks, rows, errors, rel)
    planner = Planner(text, rel, errors, notes)
    for b in blocks:                               # pre-order: outer blocks first
        planner.plan(b)
    moved = [d[1] for b in blocks for s in b.stmts if s.target for d in s.declares
             if d[0] != "namespace"]
    if forward is not None:
        fwd = {d[1] for b in blocks for s in b.stmts if s.target and is_forward(toks, code, s)
               for d in s.declares}
        full = {d[1] for b in blocks for s in b.stmts
                if s.target and not is_forward(toks, code, s) for d in s.declares}
        forward |= fwd - full
    if errors or not planner.edits:
        return text, [], errors
    try:
        new_text = drop_empty_namespaces(text, apply_edits(text, planner.edits))
    except ValueError as e:
        return text, [], [f"{rel}: {e}"]
    left = misplaced(text, new_text, rows)
    if left:
        return text, [], [f"{rel}: {m}" for m in left]
    return new_text, moved, []


def batch_headers(root: pathlib.Path, spaces: set[str]) -> set[str]:
    """Files of src/ that tools/naming/destinations.csv assigns to one of `spaces`."""
    table = root / "tools" / "naming" / "destinations.csv"
    out = set()
    if table.exists():
        with open(table, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["namespace"] in spaces:
                    out.add("src/" + r["current_file"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--namespaces", nargs="*",
                    help="namespaces whose headers the batch wraps (default: from the rows)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    table = pathlib.Path(args.table)
    rows = load_rows(table if table.is_absolute() else root / table, args.batch)
    if not rows:
        print(f"no rows for batch {args.batch}")
        return 2
    unapproved = [r.id for r in rows if r.approved.lower() not in ("yes", "y", "1", "true")]
    if unapproved and args.write:
        print(f"refusing to write: {len(unapproved)} rows not approved ({unapproved[:5]} ...)")
        return 2
    spaces = set(args.namespaces or
                 {r.new_ns.split("::")[1] for r in rows if r.new_ns.startswith("fall_n::")})
    batch_files = batch_headers(root, spaces)
    changed, errors, notes, moved = {}, [], [], collections.Counter()
    results, declared_in = [], collections.Counter()
    for f in source_files(root, args.paths):
        rel = f.relative_to(root).as_posix()
        with open(f, encoding="utf-8", errors="replace", newline="") as fh:
            text = fh.read()
        file_notes, forward = [], set()
        new_text, names, errs = wrap_text(text, rel, rows, file_notes, forward)
        results.append((f, rel, text, new_text, list(names), errs, file_notes))
        declared_in.update(set(names) - forward)    # a forward declaration is no other entity
    for f, rel, text, new_text, names, errs, file_notes in results:
        if rel not in batch_files and (errs or new_text != text):
            shared = sorted({n for n in names if declared_in[n] > 1})
            if shared or errs:
                if new_text != text or errs:
                    notes.append(f"{rel}: not a header of the batch; left alone "
                                 f"({', '.join(shared) or 'wrap errors'} also declared elsewhere)"
                                 if shared else f"{rel}: not a header of the batch; left alone")
                continue
        errors += errs
        notes += file_notes
        if new_text != text:
            changed[f] = new_text
            moved.update(names)
    manual = {r.old for r in rows if is_class_scope(r.new_ns)}
    missing = sorted(r.old for r in rows if r.kind in NAMESPACE_KINDS and moved[r.old] == 0
                     and r.old not in manual)
    print(f"batch {args.batch}: rows {len(rows)}  files changed {len(changed)}  "
          f"declarations moved {sum(moved.values())}")
    for e in errors:
        print("  error   " + e)
    for n in notes:
        print("  note    " + n)
    if missing:
        print(f"  rows with no declaration moved: {', '.join(missing[:30])}")
    if errors:
        return 1
    if args.write:
        for f, text in changed.items():
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        print(f"wrote {len(changed)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
