#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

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

Customization points. A row whose note contains [adl], or a row of kind adl (old written
`to_string(E)`; apply.py qualifies no use of either), marks its name in its scope as a
function found by argument-dependent lookup, such as labels(E) and to_string(E) of
include/fall_n/util/Label.hh. Lookup finds such an overload only in the namespace of its
parameter's type, so each overload of that name in that scope goes where the type of its
single parameter is after the batch: the target of the row of the batch that moves that
class or enum, else the namespace that declares it now. The type is looked up as written
(LocalVTKOutputProfile, vtk::Profile, Options::Mode follows the class Options), from the
overload's namespace outward, in the file itself and in every header read. The target of
the rows is only a fallback, used when the overload has no such parameter (a template
parameter, two parameters, a type that no header declares); a row of kind adl is the
fallback of the overloads that take its type. The tool prints a note for every overload:
the type it follows, or the row it falls back to. Its comment and the statements without
a declaration after it (a static_assert on its table) go with it, and runs of statements
that go to one namespace share one block. A row of such a name and scope that has no
[adl] in its note is reported: apply.py qualifies its uses.

The headers of the batch move declarations: the files of src/ whose row in
tools/naming/destinations.csv names one of the batch's namespaces (by default the
namespaces under fall_n:: that the rows move to; --namespaces overrides). Another file
moves them only when every name it would move is declared in that file alone (a header
that several namespaces share, such as PenaltyCoupling.hh). Otherwise a declaration with
a row's name there is another entity, for instance an overload of a customization point
such as labels(E) next to an enum of another module; when the type of such an overload
moves, the tool says so and leaves the overload to be moved by hand. A forward
declaration of a class in the row's old namespace is the same entity wherever it is, so
it always moves with the class and does not count as a declaration elsewhere.

Usage
  py -3.12 tools/naming/wrap.py --table tools/naming/renames.csv --batch B1w [--write]
         [--paths src tests ...] [--namespaces util petsc ...]
  py -3.12 tools/naming/wrap.py --batch B12aw B12bw [--write]
Without --write the tool reports what it would change and writes nothing. Several batches
are wrapped as one: give them together when one holds the [adl] row of an overload and
another batch of its lot moves the type it takes (B12aw and B12bw; the tool says so).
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


def _head_start(texts):
    """Index of the first token after the attributes, template heads and requires-clauses
    that open a declaration."""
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
    return k


def head_info(texts):
    """What a namespace-level statement declares: list of (kind, name, qualifiers).

    `texts` are the code-token texts of the statement up to its body or its end.
    """
    k, n = _head_start(texts), len(texts)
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


# --- customization points --------------------------------------------------------------

IDENT = re.compile(r"[A-Za-z_]\w*$")
TYPE_KINDS = {"type", "enum"}
DECORATIONS = {"const", "volatile", "&", "*", "enum", "class", "struct", "union", "typename"}
TYPE_HEAD = re.compile(r"\b(?:class|struct|union|enum)\s+(?:(?:class|struct)\s+)?"
                       r"(?:\[\[[^\]]*\]\]\s*)?([A-Za-z_]\w*)")


@dataclasses.dataclass
class AdlRow(Row):
    """A row of kind adl, read as a function row of the name it marks."""
    param: str = ""            # the parameter type it names: to_string(E) -> E


def customization_rows(rows):
    """The rows, with those of kind adl (old written `to_string(E)`) turned into function rows
    of the name they mark."""
    out = []
    for r in rows:
        if r.kind == "adl":
            name, _, rest = r.old.partition("(")
            fields = {f: getattr(r, f) for f in Row.__dataclass_fields__}
            fields.update(kind="function", old=name.strip())
            r = AdlRow(**fields, param=rest.rpartition(")")[0].strip())
        out.append(r)
    return out


def is_adl(r) -> bool:
    return isinstance(r, AdlRow) or "[adl]" in r.note


def adl_keys(rows):
    """(name, scope) of the declarations that rows mark as customization points."""
    return {(r.old, r.scope) for r in rows if is_adl(r)}


def _spell(tokens):
    out = []
    for t in tokens:
        if out and re.match(r"\w", t) and re.match(r"\w", out[-1][-1]):
            out.append(" ")
        out.append(t)
    return "".join(out)


def parameter_type(texts, name):
    """The type of the one parameter of the function `name` that `texts` declare:
    (spelling, (leading ::, [qualifier, ..., name])) for a plain, possibly qualified name,
    or (spelling, reason) when there is none."""
    k, n = _head_start(texts), len(texts)
    tparams = set(texts[:k])
    angle, j = 0, k
    while j < n:
        x = texts[j]
        if x == "<" and j > 0 and IDENT.match(texts[j - 1]):
            angle += 1
        elif x in (">", ">>") and angle:
            angle = max(0, angle - len(x))
        elif x == "(" and angle == 0:
            break
        j += 1
    if j >= n or texts[j - 1] != name:
        return "", "no parameter list"
    params, depth = [[]], 0
    for x in texts[j + 1:_skip_balanced(texts, j, "(", ")") - 1]:
        if x == "," and depth == 0:
            params.append([])
            continue
        depth += (x in ("(", "<", "[", "{")) - (x in (")", ">", "]", "}"))
        params[-1].append(x)
    spelling = ", ".join(_spell(p) for p in params)
    if not params[0]:
        return spelling, "no parameter"
    if len(params) > 1:
        return spelling, f"{len(params)} parameters"
    t = params[0]
    if "=" in t:
        t = t[:t.index("=")]                             # a default argument
    t = [x for x in t if x not in DECORATIONS]
    if len(t) >= 2 and IDENT.match(t[-1]) and IDENT.match(t[-2]):
        t = t[:-1]                                       # the parameter's own name
    glob = t[:1] == ["::"]
    t = t[1:] if glob else t
    words = t[0::2]
    if len(t) % 2 == 0 or any(x != "::" for x in t[1::2]) \
            or not all(IDENT.match(w) for w in words):
        return spelling, "not a plain type name"
    spelling = ("::" if glob else "") + "::".join(words)
    if words[0] in tparams:
        return spelling, f"{words[0]} is a template parameter"
    return spelling, (glob, words)


def type_declarations(blocks):
    """(namespace path, name) of the classes and enums declared at namespace scope."""
    return {(b.path, name) for b in blocks for s in b.stmts
            for kind, name, quals in s.declares if kind == "type" and not quals}


class TypeIndex:
    """The namespaces that declare a class or an enum, read from a set of files. A file is
    parsed only when its text declares the name asked for."""

    def __init__(self, texts):
        self.texts = texts                               # rel -> text
        self.heads = {rel: set(TYPE_HEAD.findall(t)) for rel, t in texts.items()}
        self.decls = {}                                  # rel -> type_declarations

    def declares(self, ns, name):
        for rel, heads in self.heads.items():
            if name in heads:
                if rel not in self.decls:
                    self.decls[rel] = type_declarations(parse(self.texts[rel])[2])
                if (ns, name) in self.decls[rel]:
                    return True
        return False


def enclosing(path):
    """A namespace and the namespaces around it, innermost first, the global one last."""
    parts = path.split("::") if path else []
    return ["::".join(parts[:k]) for k in range(len(parts), -1, -1)]


def type_home(glob, words, scope, declared):
    """(namespace, name) of the namespace-level class or enum that a type written in
    namespace `scope` names, or that holds it (Options::Mode), looked up from `scope`
    outward as the compiler does."""
    for base in [""] if glob else enclosing(scope):
        for k in reversed(range(len(words))):
            ns = join(base, "::".join(words[:k]))
            if declared(ns, words[k]):
                return ns, words[k]
    return None


def home_after(ns, name, rows):
    """Namespace of a class or enum after the batch: the target of its row, else where it is."""
    for r in rows:
        if r.kind in TYPE_KINDS and r.old == name and r.scope == ns \
                and not is_class_scope(r.new_ns):
            return r.new_ns
    return ns


@dataclasses.dataclass
class Route:
    """Where an overload of a customization point goes."""
    name: str
    sig: str                   # labels(Profile)
    now: str                   # its namespace before the wrap
    target: str
    how: str                   # what placed it, for the notes
    owner: tuple | None = None  # (namespace, name) of the type it takes, when found


def route_adl(toks, code, blocks, rows, rel, declared, errors, routes):
    """Targets of the overloads of customization points. Argument-dependent lookup finds
    labels(E) and to_string(E) only in the namespace of E, so each overload goes where the
    class or enum it takes is after the batch. The target of its rows is the fallback, used
    when that type cannot be found; a row of kind adl is the fallback of the overloads that
    take its type. Each overload is recorded in `routes` as a Route."""
    keyed = collections.defaultdict(list)
    for r in rows:
        if r.kind in NAMESPACE_KINDS:
            keyed[(r.old, r.scope)].append(r)
    keys = {k for k, rs in keyed.items() if any(is_adl(r) for r in rs)}
    for b in blocks:
        for s in b.stmts:
            hits = [(kind, name) for kind, name, quals in s.declares
                    if (name, b.path) in keys and not quals]
            if not hits:
                continue
            kind, name = hits[0]
            texts = [toks[c].text for c in code[s.first:s.last + 1]]
            spelling, written = parameter_type(texts, name) if kind == "function" \
                else ("", f"a {kind}, not a function")
            leaf, found = None, None
            if isinstance(written, tuple):
                glob, words = written
                leaf = words[-1]
                found = type_home(glob, words, b.path, declared)
                reason = f"no class or enum {spelling} around '{b.path}' in the files read"
            else:
                reason = written
            sig = f"{name}({spelling})"
            rs = keyed[(name, b.path)]
            typed = [r for r in rs if getattr(r, "param", "")
                     and r.param.rsplit("::", 1)[-1] == leaf]
            if found:
                target, owner = home_after(*found, rows), join(*found)
                how = f"follows {owner} to {target}" if target != b.path \
                    else f"stays in '{target}' with {owner}"
                how += "".join(f" (row {r.id} said {r.new_ns})" for r in typed
                               if r.new_ns != target)
            else:
                fallback = typed or [r for r in rs if not getattr(r, "param", "")] or rs
                targets = sorted({r.new_ns for r in fallback})
                if len(targets) > 1:
                    errors.append(f"{rel}: {sig} ({reason}) has rows to {targets}")
                    continue
                target = targets[0]
                how = f"follows row {fallback[0].id} to {target} (fallback: {reason})"
            s.target = target if target != b.path else None
            routes.append(Route(name, sig, b.path, target, how, found))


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


def misplaced(old_text, new_text, rows, adl_moves=()):
    """Names whose declarations did not land where the rows send them.

    For each name, every path that a row moves away from must be empty after the edit and
    every target must hold what it held before plus what its rows moved in. Rows that go
    into a class are interface steps and are left out. The overloads of customization
    points move one by one: `adl_moves` lists them as (name, namespace now, target).
    """
    before, after = declaration_counts(old_text, rows), declaration_counts(new_text, rows)
    keys = adl_keys(rows)
    by_name = collections.defaultdict(list)
    for r in rows:
        if r.kind in NAMESPACE_KINDS and r.scope != r.new_ns and not is_class_scope(r.new_ns) \
                and (r.old, r.scope) not in keys:
            by_name[r.old].append(r)
    moves = collections.defaultdict(list)
    for name, source, target in adl_moves:
        moves[name].append((source, target))
    bad = []
    for name in list(by_name) + [n for n in moves if n not in by_name]:
        rs = by_name.get(name, [])
        sources = {r.scope for r in rs}
        expect = collections.Counter()
        for path in sources | {r.new_ns for r in rs} | {p for m in moves[name] for p in m}:
            expect[path] = 0 if path in sources else before[(name, path)]
        for r in rs:
            expect[r.new_ns] += before[(name, r.scope)]
        for source, target in moves[name]:
            expect[source] -= 1
            expect[target] += 1
        for path, n in expect.items():
            if after[(name, path)] != n:
                bad.append(f"{name}: expected {n} declarations in '{path}' after the edit, "
                           f"found {after[(name, path)]}")
    return bad


def is_forward(toks, code, s) -> bool:
    """A class, struct or union declared without a body (`template <...> class X;`)."""
    texts = [toks[code[i]].text for i in range(s.first, s.last + 1)]
    return "{" not in texts and any(t in ("class", "struct", "union") for t in texts)


def wrap_text(text, rel, rows, notes=None, forward=None, types=None, routes=None):
    """Wrap one file. Returns (new_text, moved_names, errors). `forward`, when given, is
    filled with the moved names that this file only forward-declares. `types`, a TypeIndex,
    finds the classes and enums of other files that customization points take; `routes`,
    when given, is filled as route_adl does."""
    errors = []
    notes = [] if notes is None else notes
    routes = [] if routes is None else routes
    rows = customization_rows(rows)
    names = {r.old for r in rows if r.kind in NAMESPACE_KINDS}
    if not names & set(re.findall(r"[A-Za-z_]\w*", text)):
        return text, [], []
    toks, code, blocks = parse(text)
    for b in blocks:
        for s in b.stmts:
            attach_extents(text, toks, code, s)
    keys = adl_keys(rows)
    assign_targets(blocks, [r for r in rows if (r.old, r.scope) not in keys], errors, rel)
    local = type_declarations(blocks)

    def declared(ns, name):
        return (ns, name) in local or (types is not None and types.declares(ns, name))
    route_adl(toks, code, blocks, rows, rel, declared, errors, routes)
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
    left = misplaced(text, new_text, rows, [(r.name, r.now, r.target) for r in routes
                                            if r.target != r.now
                                            and not is_class_scope(r.target)])
    if left:
        return text, [], [f"{rel}: {m}" for m in left]
    return new_text, moved, []


def lot_of(batch):
    """The lot of a batch: B12aw and B12bw (and B12a) belong to B12."""
    return re.sub(r"[a-z]*$", "", batch)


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
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Customization points: a row with [adl] in its note, or a row of kind adl "
               "(old written to_string(E)), marks its name in its scope as found by "
               "argument-dependent lookup. Each overload then goes to the namespace of its "
               "parameter's type after the batch; the row's target is only the fallback. "
               "See the module docstring.")
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--batch", nargs="+", required=True,
                    help="the wrap batch; several (B12aw B12bw) are wrapped as one, so that "
                         "an overload whose type the other batch moves follows it")
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--namespaces", nargs="*",
                    help="namespaces whose headers the batch wraps (default: from the rows)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    table = pathlib.Path(args.table)
    table = table if table.is_absolute() else root / table
    rows = customization_rows([r for b in args.batch for r in load_rows(table, b)])
    batch = " ".join(args.batch)
    if not rows:
        print(f"no rows for batch {batch}")
        return 2
    unapproved = [r.id for r in rows if r.approved.lower() not in ("yes", "y", "1", "true")]
    if unapproved and args.write:
        print(f"refusing to write: {len(unapproved)} rows not approved ({unapproved[:5]} ...)")
        return 2
    spaces = set(args.namespaces or
                 {r.new_ns.split("::")[1] for r in rows if r.new_ns.startswith("fall_n::")})
    batch_files = batch_headers(root, spaces)
    changed, errors, notes, moved = {}, [], [], collections.Counter()
    results, declared_in, routed = [], collections.Counter(), collections.Counter()
    keys = adl_keys(rows)
    notes += [f"row {r.id}: {r.old} in '{r.scope}' is a customization point (another row "
              f"says so) but its note has no [adl]: apply.py will qualify its uses with "
              f"{r.new_ns}" for r in rows if (r.old, r.scope) in keys and not is_adl(r)]
    # other batches of the lot (B12bw for B12aw), whose rows may move the type of an overload
    lots = {lot_of(b) for b in args.batch}
    others = [r for r in customization_rows(load_rows(table, None))
              if r.batch not in args.batch and lot_of(r.batch) in lots]
    moved_later = {(r.scope, r.old): r for r in others if r.kind in TYPE_KINDS
                   and r.new_ns != r.scope and not is_class_scope(r.new_ns)}
    adl_later = {(r.old, r.scope, r.batch) for r in others if is_adl(r)}
    texts = {}
    for f in source_files(root, args.paths):
        with open(f, encoding="utf-8", errors="replace", newline="") as fh:
            texts[f] = fh.read()
    types = TypeIndex({f.relative_to(root).as_posix(): t for f, t in texts.items()
                       if f.suffix in (".hh", ".h", ".hpp")})
    for f, text in texts.items():
        rel = f.relative_to(root).as_posix()
        file_notes, forward, file_routes = [], set(), []
        new_text, names, errs = wrap_text(text, rel, rows, file_notes, forward, types,
                                          file_routes)
        declares = set(names) | {r.name for r in file_routes}   # moved or staying overloads
        results.append((f, rel, text, new_text, list(names), declares, errs, file_notes,
                        file_routes))
        declared_in.update(declares - forward)      # a forward declaration is no other entity
    for f, rel, text, new_text, names, declares, errs, file_notes, file_routes in results:
        if rel not in batch_files and (errs or new_text != text):
            shared = sorted({n for n in declares if declared_in[n] > 1})
            if shared or errs:
                if new_text != text or errs:
                    notes.append(f"{rel}: not a header of the batch; left alone "
                                 f"({', '.join(shared) or 'wrap errors'} also declared elsewhere)"
                                 if shared else f"{rel}: not a header of the batch; left alone")
                    notes += [f"{rel}: {r.sig} {r.how}, but the file is left alone: move it "
                              f"by hand" for r in file_routes if r.owner and r.target != r.now]
                continue
        errors += errs
        if rel in batch_files or new_text != text:
            for r in file_routes:
                notes.append(f"{rel}: {r.sig} {r.how}")
                later = moved_later.get(r.owner) if r.target == r.now else None
                if later and (r.name, r.now, later.batch) not in adl_later:
                    notes.append(f"{rel}: {r.sig} stays behind when batch {later.batch} "
                                 f"moves {join(*r.owner)} to {later.new_ns} (no [adl] row "
                                 f"there): wrap the batches together, --batch {batch} "
                                 f"{later.batch}")
        notes += file_notes
        routed.update(r.name for r in file_routes)
        if new_text != text:
            changed[f] = new_text
            moved.update(names)
    manual = {r.old for r in rows if is_class_scope(r.new_ns)}
    missing = sorted(r.old for r in rows if r.kind in NAMESPACE_KINDS and moved[r.old] == 0
                     and r.old not in manual and r.old not in routed)
    print(f"batch {batch}: rows {len(rows)}  files changed {len(changed)}  "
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
