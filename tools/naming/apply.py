#!/usr/bin/env python3
"""Apply a batch of the rename table to the C++ sources (plan section J2).

The tool is token based and driven by tools/naming/renames.csv. Every substitution of a
batch happens in one pass, so renames never chain. String literals and #include operands
are never touched. Comments are touched only for rows whose `docs` column says so.

Rows
  id, batch, kind, old, new, scope, docs, note, approved

  kind    type | concept | alias | enum | function | constant | macro | namespace   (entities
          that live in a namespace), member | enumerator (members of a class or of an enum
          class), local | tparam (names that live in one file)
  old     the current leaf name
  new     for namespace entities the full new name (fall_n::mat::IsotropicElastic); for
          members, locals and template parameters the new leaf
  scope   for namespace entities the current enclosing namespace ("" for the global
          namespace); for members "class:Name" or "enum:Name"; for locals and template
          parameters "file:<path>"
  docs    code (default) | comments (also rename inside comments)

Spelling. A namespace entity is written as the shortest name that lookup finds from the
site: the bare name inside its new namespace, `mat::Name` inside another fall_n namespace,
and the full name elsewhere, unless a using-directive makes a shorter form valid.

Checks before writing (any failure stops the batch)
  - two rows with the same old name and scope
  - an old name declared by more than one entity without a scope on its rows
  - a new name that is already declared in the target namespace, an enclosing one or a
    nested one (silent capture of overloads); a function row whose note says "overload"
    joins the set, and a row whose note says "clash checked: <reason>" is accepted
  - a member row whose old name is also a common external member (std, Eigen, PETSc, VTK)
    is applied only where the class is known, never after . or ->
Checks after writing
  - the number of concept declarations and static_asserts in each file is unchanged
  - every member named inside a requires-expression is still declared somewhere
  - no old name of the batch remains in code, except the sites reported as ambiguous

Usage
  py -3.12 tools/naming/apply.py --table tools/naming/renames.csv --batch B1 [--write]
         [--positions forced.csv] [--ambiguous-out ambiguous.csv] [--paths src tests ...]
Without --write the tool reports what it would change and writes nothing.

Positions (--positions) is a CSV with the columns path,line,old,new and an optional
column: a code token whose text is `old` at that place is replaced by `new` whatever the
analysis says. Without a column every such token of the line is forced; with one (1-based,
counted in characters of the file as it is before the batch) only the token that starts
there. Extra columns are ignored. --ambiguous-out writes every site reported as ambiguous
(path,line,column,old), not only the first 40 that are printed. tools/naming/loop.py fills
the positions from the compiler's diagnostics.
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
from check import CPP_KEYWORDS, NAMESPACES, SUBNAMESPACES  # noqa: E402
# namespaces a member name can coincide with: `mesh::Cell` names the namespace
QUALIFIER_NAMESPACES = frozenset(NAMESPACES) | frozenset(SUBNAMESPACES)

NAMESPACE_KINDS = {"type", "concept", "alias", "enum", "function", "constant", "macro",
                   "namespace"}
MEMBER_KINDS = {"member", "enumerator"}
FILE_KINDS = {"local", "tparam"}
EXTERNAL_MEMBERS = {
    "solve", "size", "data", "rows", "cols", "transpose", "norm", "squaredNorm", "setZero",
    "compute", "resize", "begin", "end", "push_back", "emplace_back", "reserve", "clear",
    "insert", "erase", "find", "count", "at", "front", "back", "empty", "reset", "get",
    "value", "swap", "fill", "sum", "dot", "cross", "inverse", "determinant", "block",
    "segment", "head", "tail", "row", "col", "coeff", "coeffRef", "eval", "info", "matrixU",
    "matrixL", "analyzePattern", "factorize", "Update", "Write", "SetFileName", "Modified",
    "GetOutput", "SetInputData", "first", "second", "load", "store", "lock", "unlock",
    "str", "c_str", "string", "what", "name", "type", "min", "max", "abs", "setup", "step",
    "update", "evaluate", "commit", "revert", "state", "result", "options",
}

TOKEN = re.compile(
    r'(?P<raw>R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)")'
    r'|(?P<str>"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>'(?:\\.|[^'\\\n])+')"
    r"|(?P<lc>//[^\n]*)"
    r"|(?P<bc>/\*(?:.|\n)*?\*/)"
    r"|(?P<inc>^[ \t]*#[ \t]*include[^\n]*)"
    r"|(?P<pp>^[ \t]*#)"
    r"|(?P<id>[A-Za-z_]\w*)"
    r"|(?P<num>\d[\w.']*)"
    r"|(?P<op>::|->|[{}()\[\];<>=,.:*&~])"
    r"|(?P<ws>\s+)"
    r"|(?P<other>.)", re.M)


@dataclasses.dataclass
class Row:
    id: str
    batch: str
    kind: str
    old: str
    new: str
    scope: str
    docs: str
    note: str
    approved: str

    @property
    def new_ns(self) -> str:
        return self.new.rsplit("::", 1)[0] if "::" in self.new else ""

    @property
    def new_leaf(self) -> str:
        return self.new.rsplit("::", 1)[-1]


@dataclasses.dataclass
class Tok:
    kind: str
    text: str
    start: int
    line: int


def tokenize(text: str) -> list[Tok]:
    toks, line = [], 1
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind == "d":
            kind = "raw"
        toks.append(Tok(kind, m.group(0), m.start(), line))
        line += m.group(0).count("\n")
    return toks


# --- scope tracking --------------------------------------------------------------------

@dataclasses.dataclass
class Frame:
    kind: str                     # ns | class | method | block
    name: str = ""                # namespace path piece or class name
    usings: list = dataclasses.field(default_factory=list)
    aliases: dict = dataclasses.field(default_factory=dict)   # namespace aliases
    enums: list = dataclasses.field(default_factory=list)     # `using enum E;` in this scope


def code_tokens(toks):
    """Indices of tokens that are C++ code (no comments, literals, whitespace)."""
    return [i for i, t in enumerate(toks) if t.kind in ("id", "num", "op", "other", "pp")]


class Site:
    __slots__ = ("index", "ns", "classes", "usings", "qual_start", "qualifiers", "leading",
                 "member_access", "declares", "aliases", "called", "using_declared",
                 "template_qualified", "enums")

    def __init__(self, index, ns, classes, usings, qual_start, qualifiers, leading, member,
                 declares):
        self.index, self.ns, self.classes, self.usings = index, ns, classes, usings
        self.qual_start, self.qualifiers, self.leading = qual_start, qualifiers, leading
        self.member_access, self.declares = member, declares
        self.aliases = {}
        self.called = False          # the next code token is "(" (a call, perhaps found by ADL)
        self.using_declared = False  # a using-declaration earlier in the file names this leaf
        self.template_qualified = False  # Class<...>::name: a member of a class template
        self.enums = []              # enums brought into scope by `using enum`, innermost last


def preprocessor_lines(text: str) -> set[int]:
    """Line numbers of preprocessor directives, continuation lines included."""
    out, cont = set(), False
    for n, line in enumerate(text.split("\n"), start=1):
        if cont or line.lstrip().lstrip("\ufeff").startswith("#"):
            out.add(n)
            cont = line.rstrip("\r").endswith("\\")
        else:
            cont = False
    return out


# Keywords after which `name(` is a call: everything else that is an identifier before the
# name is a type, and `Type name(` declares a function or a variable.
CALL_PRECEDERS = {"return", "throw", "case", "else", "do", "co_return", "co_yield",
                  "co_await", "not", "and", "or", "xor", "bitand", "bitor", "compl",
                  "sizeof", "typeid", "new", "delete", "requires"}


def declarator(toks, code, pos) -> bool:
    """True when the identifier at code position `pos` is declared, not called:
    `double trace(n, 0.0)`, `auto recover_internal(...)`, `std::vector<double> sym(n)`."""
    if pos == 0:
        return False
    prev = toks[code[pos - 1]]
    if prev.kind == "id":
        return prev.text not in CALL_PRECEDERS
    if prev.text == ">":                      # the end of a template-id: a type
        depth, k = 0, pos - 1
        while k >= 0:
            depth += {">": 1, "<": -1, ">>": 2}.get(toks[code[k]].text, 0)
            if depth == 0:
                return k >= 1 and toks[code[k - 1]].kind == "id"
            if toks[code[k]].text in (";", "{", "}", "(", ")"):
                return False
            k -= 1
    return False


def after_template_args(toks, code, pos) -> str:
    """The code token after the template argument list that opens after `pos`
    (`node_ijk<n...>(i)` gives "("), or "" when the `<` does not close as one."""
    depth, k = 0, pos + 1
    while k < len(code):
        tx = toks[code[k]].text
        if tx in (";", "{", "}"):
            return ""
        depth += {"<": 1, ">": -1, ">>": -2}.get(tx, 0)
        k += 1
        if depth <= 0:
            return toks[code[k]].text if depth == 0 and k < len(code) else ""
    return ""


def class_head(toks, code, pos):
    """The name of the class whose definition starts at the `class`, `struct` or `union`
    token at code position `pos`, or None when the head declares or names a class without
    defining it. The head may carry `alignas(...)`, an explicit specialization's template
    arguments, `final` and a base clause whose arguments hold parentheses
    (`class CellRule : public PointTable<(n*...), Points>`)."""
    n = len(code)
    text = lambda k: toks[code[k]].text if k < n else ""

    def skip(k, opening, closing):                  # k at `opening`; returns past its match
        depth = 0
        while k < n:
            tx = text(k)
            if tx in opening:
                depth += 1
            elif tx in closing:
                depth -= 2 if tx == ">>" else 1
            elif tx in (";", "{", "}") and depth > 0 and opening == ("<",):
                return None                         # not a template argument list
            k += 1
            if depth <= 0:
                return k
        return None

    k = pos + 1
    if text(k) == "alignas" and text(k + 1) == "(":
        k = skip(k + 1, ("(",), (")",))
        if k is None:
            return None
    if k >= n or toks[code[k]].kind != "id":
        return None
    name, k = text(k), k + 1
    if text(k) == "<":
        k = skip(k, ("<",), (">", ">>"))
        if k is None:
            return None
    if text(k) == "final":
        k += 1
    if text(k) == ":":                              # base clause
        depth, k = 0, k + 1
        while k < n:
            tx = text(k)
            if tx in ("<", "("):
                depth += 1
            elif tx in (">", ")"):
                depth -= 1
            elif tx == ">>":
                depth -= 2
            elif tx in ("{", ";") and depth <= 0:
                break
            k += 1
    return name if text(k) == "{" else None


def walk(toks, wanted: set[str], pp_lines: set[int], types=frozenset()):
    """Yield a Site for every code identifier whose text is in `wanted`.

    `types` holds the old names of type rows: after `->` such a name is a trailing return
    type, not a member access.
    """
    code = code_tokens(toks)
    frames: list[Frame] = []
    file_usings: list[str] = []
    file_enums: list[str] = []
    file_aliases: dict[str, str] = {}
    using_leaves: set[str] = set()
    pending: Frame | None = None
    stmt_start = 0
    for pos, i in enumerate(code):
        t = toks[i]
        if t.kind == "pp":
            continue
        prev = toks[code[pos - 1]].text if pos else ""
        nxt = toks[code[pos + 1]].text if pos + 1 < len(code) else ""
        if t.line not in pp_lines:
            if t.text == "namespace" and pos + 2 < len(code) and toks[code[pos + 2]].text == "=":
                k, names = pos + 3, []
                while k < len(code) and toks[code[k]].text != ";":
                    if toks[code[k]].kind == "id":
                        names.append(toks[code[k]].text)
                    k += 1
                (frames[-1].aliases if frames else file_aliases)[nxt] = "::".join(names)
            elif t.text == "namespace" and nxt != "=" and pos + 1 < len(code):
                names, k = [], pos + 1
                while k < len(code) and toks[code[k]].text not in ("{", ";", "="):
                    if toks[code[k]].kind == "id" and toks[code[k]].text != "inline":
                        names.append(toks[code[k]].text)
                    k += 1
                if k < len(code) and toks[code[k]].text == "{":
                    pending = Frame("ns", "::".join(names))
            elif t.text == "enum" and prev != "using":
                # the body of `enum [class|struct] E [: base] {` is the scope of E's enumerators
                k = pos + 1
                if k < len(code) and toks[code[k]].text in ("class", "struct"):
                    k += 1
                if k < len(code) and toks[code[k]].kind == "id":
                    name, j = toks[code[k]].text, k + 1
                    while j < len(code) and toks[code[j]].text not in ("{", ";", "(", ")", "=",
                                                                         ",", ">"):
                        j += 1
                    if j < len(code) and toks[code[j]].text == "{":
                        pending = Frame("class", name)
            elif t.text == "using" and nxt == "enum":
                k, names = pos + 2, []
                while k < len(code) and toks[code[k]].text != ";":
                    if toks[code[k]].kind == "id" and toks[code[k]].text != "typename":
                        names.append(toks[code[k]].text)
                    k += 1
                if names:
                    (frames[-1].enums if frames else file_enums).append(names[-1])
            elif t.text in ("class", "struct", "union") and prev != "enum" \
                    and pos + 1 < len(code) and toks[code[pos + 1]].kind == "id":
                name = class_head(toks, code, pos)
                if name:
                    pending = Frame("class", name)
            elif t.text == "using" and nxt == "namespace":
                k, names = pos + 2, []
                while k < len(code) and toks[code[k]].text != ";":
                    if toks[code[k]].kind == "id":
                        names.append(toks[code[k]].text)
                    k += 1
                target = "::".join(names)
                if frames:
                    frames[-1].usings.append(target)
                else:
                    file_usings.append(target)
            elif t.text == "using" and nxt not in ("namespace", "enum"):
                k, names, qualified = pos + 1, [], False
                while k < len(code) and toks[code[k]].text not in (";", "=", "{", "("):
                    if toks[code[k]].text == "::":
                        qualified = True
                    elif toks[code[k]].kind == "id" and toks[code[k]].text != "typename":
                        names.append(toks[code[k]].text)
                    k += 1
                if qualified and names and k < len(code) and toks[code[k]].text == ";":
                    using_leaves.add(names[-1])
            elif t.text == "{":
                frame = pending
                if frame is None:
                    frame = Frame("block")
                    # out-of-line member definition: Class::name( ... ) {
                    head = [toks[code[k]].text for k in range(stmt_start, pos)]
                    if "(" in head:
                        p = head.index("(")
                        if p >= 3 and head[p - 2] == "::":
                            frame = Frame("method", head[p - 3])
                frames.append(frame)
                pending = None
                stmt_start = pos + 1
                continue
            elif t.text == "}":
                if frames:
                    frames.pop()
                stmt_start = pos + 1
                continue
            elif t.text == ";":
                stmt_start = pos + 1
        if t.kind != "id" or t.text not in wanted:
            continue
        # qualifier chain A::B::name, possibly with a leading ::
        qualifiers, k, template_qualified = [], pos, False
        while k >= 2 and toks[code[k - 1]].text == "::":
            before = toks[code[k - 2]]
            if before.kind == "id" and before.text not in CPP_KEYWORDS:
                qualifiers.insert(0, before.text)
                k -= 2
                continue
            if before.text in (">", ">>"):        # Tensor2<3>::name: a class template
                depth, j = 0, k - 2
                while j >= 0:
                    depth += {">": 1, ">>": 2, "<": -1}.get(toks[code[j]].text, 0)
                    if depth <= 0:
                        break
                    j -= 1
                if j >= 1 and toks[code[j - 1]].kind == "id":
                    qualifiers.insert(0, toks[code[j - 1]].text)
                    template_qualified = True
                    k = j - 1
                    continue
            break
        leading = k >= 1 and toks[code[k - 1]].text == "::"
        if leading:
            k -= 1
        member = prev == "." or (prev == "template" and pos >= 2 and
                                  toks[code[pos - 2]].text in (".", "->"))
        if prev == "->" and not qualifiers:
            # `x->name` is member access; `) -> Type {` and `{ e } -> Concept` are types
            before = toks[code[pos - 2]].text if pos >= 2 else ""
            member = before != "}" and nxt not in ("{", "requires", "noexcept", ";", "=") \
                and t.text not in types            # `f(...) -> Rule<D>` names a type
        ns = "::".join(f.name for f in frames if f.kind == "ns" and f.name)
        classes = [f.name for f in frames if f.kind in ("class", "method")]
        usings = list(file_usings) + [u for f in frames for u in f.usings]
        aliases = dict(file_aliases)
        for f in frames:
            aliases.update(f.aliases)
        using_enum = prev == "enum" and pos >= 2 and toks[code[pos - 2]].text == "using"
        declares = not qualifiers and not using_enum and (
            prev in ("class", "struct", "union", "enum", "concept", "namespace")
            or (prev == "using" and nxt == "=")
            or (prev in ("class", "struct") and pos >= 2 and toks[code[pos - 2]].text == "enum"))
        site = Site(i, ns, classes, usings, code[k], qualifiers, leading, member, declares)
        site.aliases = aliases
        site.called = (nxt == "(" or (nxt == "<" and after_template_args(toks, code, pos)
                                       == "(")) and not declarator(toks, code, pos)
        site.template_qualified = template_qualified
        site.using_declared = t.text in using_leaves
        site.enums = list(file_enums) + [e for f in frames for e in f.enums]
        yield site


# --- spelling --------------------------------------------------------------------------

def spell(row: Row, site: Site, hidden: bool = False) -> str:
    """Shortest spelling of row.new that lookup finds at the site.

    `hidden`: an enclosing class of the site declares a member with the new leaf, so the
    bare leaf would name that member (`struct S { static J jac(); ... old::jac(x) }` must
    not become `jac(x)`, which calls itself). The site then keeps the last component of the
    target namespace, which lookup from inside it still finds."""
    target_ns, leaf = row.new_ns, row.new_leaf
    if site.leading:
        return "::" + row.new
    ns = site.ns
    if hidden:
        if not target_ns:
            return "::" + leaf
        inner = target_ns.rsplit("::", 1)[-1]
        if ns == target_ns or ns.startswith(target_ns + "::") or target_ns in site.usings:
            return inner + "::" + leaf
    # inside the target namespace or one nested in it
    if target_ns and (ns == target_ns or ns.startswith(target_ns + "::")):
        return leaf
    if not target_ns:
        return leaf
    # a using-directive for the target namespace
    if target_ns in site.usings:
        return leaf
    # relative to the longest enclosing namespace that prefixes the target
    parts = ns.split("::") if ns else []
    for k in range(len(parts), 0, -1):
        base = "::".join(parts[:k])
        if target_ns.startswith(base + "::"):
            return target_ns[len(base) + 2:] + "::" + leaf
    for u in site.usings:
        if target_ns.startswith(u + "::"):
            return target_ns[len(u) + 2:] + "::" + leaf
    return row.new


FOREIGN = object()   # the site names another entity that shares the leaf


def resolve(rows: list[Row], site: Site, homes=None):
    """Pick the row a namespace-entity site refers to, None when ambiguous, or FOREIGN when
    lookup finds a different entity with the same leaf first.

    `homes` maps a leaf to the namespaces that declare an entity with it (members and
    locals excluded). A namespace that declares the leaf without being the old or the new
    namespace of a row holds a different entity: lookup that reaches it stops there.
    """
    if site.member_access:
        return None
    homes = (homes or {}).get(rows[0].old, set())
    ours = {r.scope for r in rows} | {r.new_ns for r in rows}
    foreign = homes - ours
    if site.qualifiers:
        quals = list(site.qualifiers)
        absolute = site.leading
        if quals[0] in site.aliases:
            quals = site.aliases[quals[0]].split("::") + quals[1:]
            absolute = True                  # an alias names a full namespace path
        chain = "::".join(quals)
        if absolute:
            cands = [r for r in rows if r.scope == chain]
            if not cands and chain in foreign:
                return FOREIGN
        else:
            parts = site.ns.split("::") if site.ns else []
            cands = []
            for k in range(len(parts), -1, -1):
                full = "::".join(parts[:k] + [chain]) if k else chain
                cands = [r for r in rows if r.scope == full]
                if cands:
                    break
                if full in foreign:
                    return FOREIGN
            if not cands:
                for u in site.usings:
                    cands = [r for r in rows if r.scope == u + "::" + chain]
                    if cands:
                        break
            if not cands and not any(h == chain or h.endswith("::" + chain) for h in foreign):
                # a block the wrap commit moved keeps the qualifiers it wrote for its old
                # namespace (ops:: inside continuum::strain means continuum::ops)
                cands = [r for r in rows if r.scope.endswith("::" + chain)]
        return cands[0] if len(cands) == 1 else None
    # unqualified: innermost enclosing namespace, then using-directives, then a unique row.
    # A namespace matches a row as its old namespace or as its new one: after the wrap
    # commit, the moved declarations and their neighbours already sit in the new namespace
    # and name each other by the leaf.
    parts = site.ns.split("::") if site.ns else []
    for k in range(len(parts), -1, -1):
        scope = "::".join(parts[:k])
        cands = [r for r in rows if r.scope == scope or (scope and r.new_ns == scope)]
        if len(cands) == 1:
            return cands[0]
        if not cands and scope in foreign:
            return FOREIGN                  # a local entity hides the row's entity here
    for u in site.usings:
        cands = [r for r in rows if r.scope == u]
        if len(cands) == 1:
            return cands[0]
    # Outside the row's namespaces and without a using-directive, an unqualified name reaches
    # the entity only through a using-declaration or, for a call, argument-dependent lookup.
    # Anything else (a local variable, a member of another class) is a different entity.
    if len(rows) == 1 and (site.called or site.using_declared):
        return rows[0]
    return None


def resolve_member(rows: list[Row], site: Site, external: set[str], declared_elsewhere,
                   owners=None):
    """Pick a member row, or None when the class at the site is unknown.

    An unqualified name inside a class body is looked up in that class, then in the
    enclosing classes (a nested struct sees its outer class's aliases), unless a class on
    the way declares the name itself. Enumerators also come into scope with `using enum`.
    A name qualified by another class or namespace (`M::StorageIndex`) is not the member.
    """
    by_class = {r.scope.split(":", 1)[1].split("::")[-1]: r for r in rows}
    if site.qualifiers and site.qualifiers[-1] in by_class:
        return by_class[site.qualifiers[-1]]
    if site.qualifiers and not site.member_access:
        return None
    if not site.member_access:
        for e in reversed(site.enums):
            if e in by_class:
                return by_class[e]
        name = rows[0].old
        for c in reversed(site.classes):
            if c in by_class:
                return by_class[c]
            if owners is not None and c in owners.get(name, ()):
                return None                    # the inner class declares its own `name`
    if site.member_access and len(rows) == 1 and rows[0].old not in external \
            and not declared_elsewhere(rows[0]):
        return rows[0]
    return None


# --- driver ----------------------------------------------------------------------------

def load_rows(path, batch):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if batch and r["batch"] != batch:
            continue
        rows.append(Row(**{k: (r.get(k) or "").strip() for k in Row.__dataclass_fields__}))
    return rows


def enclosed_lines(text: str) -> set[int]:
    """Lines that start inside a brace that is not a namespace: a class body, a function
    body, an initializer. A declaration there is not a namespace entity."""
    toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc", "str", "chr", "raw")]
    out, stack, pending_ns, last_line = set(), [], False, 1
    for i, t in enumerate(toks):
        if t.line > last_line:
            if any(k != "ns" for k in stack):
                out.update(range(last_line + 1, t.line + 1))
            last_line = t.line
        if t.text == "namespace" and t.kind == "id":
            pending_ns = True
        elif t.text == "{":
            stack.append("ns" if pending_ns else "other")
            pending_ns = False
        elif t.text == "}":
            if stack:
                stack.pop()
        elif t.text in (";", "=", "(") and pending_ns:
            pending_ns = False              # namespace alias or something else
    return out


def declared_names(files):
    """Map name -> set of (declaration kind, enclosing namespace) (lexical, from check.py).

    Entity declarations on lines inside a class or function body are members or locals,
    not namespace entities, and are left out."""
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    import check  # noqa: E402
    entity = {"type", "concept", "alias", "enum", "function", "namespace", "constant"}
    decl_names = collections.defaultdict(set)
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        tokens, macros = check.lex(text)
        sc = check.Scanner(str(f), tokens, macros)
        sc.scan()
        inside = enclosed_lines(text)
        for kind, name, line, scope in sc.decls:
            if kind in entity and line in inside:
                continue
            decl_names[name].add((kind, scope or ""))
    return decl_names


def is_class_scope(target: str) -> bool:
    """A target whose last segment is UpperCamel names a class, not a namespace."""
    last = target.rsplit("::", 1)[-1]
    return bool(last) and last[0].isupper()


def related(scope: str, target: str) -> bool:
    """True when a declaration in `scope` can clash with a new name in `target`: the same
    namespace, an enclosing one or the global namespace (lookup inside the target reaches
    it), or a namespace nested in the target (it hides the new name there, where the
    rename spells it unqualified)."""
    return (scope == target or not scope or target.startswith(scope + "::")
            or scope.startswith(target + "::"))


MEMBER_FOLLOWERS = {"(", ";", "=", "{", "[", ","}


def member_owners(texts):
    """Map member name -> set of classes whose body declares it, over source texts.

    Lexical: an identifier directly in a class body (not inside a member function body,
    an initializer, a parameter list or a template argument list) followed by ( ; = { [
    or , is a member of that class. Over-approximation is safe here: it can only make a
    site ambiguous.
    """
    owners = collections.defaultdict(set)
    for text in texts:
        toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc")]
        frames = []          # (kind, name, paren depth at push)
        pending = None       # class name waiting for its '{'
        parens = 0
        init = False         # inside the initializer of a class-level declaration
        angles = 0           # template argument depth at class level: std::array<Point, N>
        i, n = 0, len(toks)
        while i < n:
            t = toks[i]
            if t.text in ("class", "struct", "union") and t.kind == "id" \
                    and not (i and toks[i - 1].text == "enum"):
                j = i + 1
                if j < n and toks[j].text == "alignas":            # alignas(16) Name
                    depth, j = 0, j + 1
                    while j < n:
                        depth += {"(": 1, ")": -1}.get(toks[j].text, 0)
                        j += 1
                        if depth == 0:
                            break
                name = toks[j].text if j < n and toks[j].kind == "id" else None
                k = j + 1
                if name and k < n and toks[k].text == "<":      # explicit specialization
                    depth = 0
                    while k < n:
                        depth += {"<": 1, ">": -1}.get(toks[k].text, 0)
                        k += 1
                        if depth == 0:
                            break
                if name and k < n and (toks[k].text in ("{", ":", "final")):
                    pending = name
                i = j + 1 if name else i + 1
                continue
            at_class = bool(frames) and frames[-1][0] == "class" and parens == frames[-1][2]
            if t.text == "(":
                parens += 1
            elif t.text == ")":
                parens -= 1
            elif t.text == "<" and at_class and i and toks[i - 1].kind == "id":
                angles += 1
            elif t.text in (">", ">>") and angles:
                angles = max(0, angles - len(t.text))
            elif t.text == "=" and at_class and not angles:
                init = True                    # `n = simplex_num_nodes(D, Order);`
            elif t.text == ";" and pending and parens == 0:
                pending = None
                angles = 0
            elif t.text == "{":
                frames.append(("class" if pending else "block", pending or "", parens))
                pending = None
                angles = 0
            elif t.text == "}":
                if frames:
                    frames.pop()
                angles = 0
            elif t.kind == "id" and at_class and not angles and not init \
                    and t.text not in CPP_KEYWORDS \
                    and i + 1 < n and toks[i + 1].text in MEMBER_FOLLOWERS:
                owners[t.text].add(frames[-1][1])
            if t.text == ";" or (t.text == "," and at_class and not angles):
                angles = 0
                if at_class or not frames:
                    init = False
            i += 1
    return owners


def nested_types(texts):
    """Map class name -> names of the types, enums and aliases declared in its body.

    Lexical, like member_owners. A site inside such a class, or qualified by it, names
    the nested entity and not a namespace entity with the same leaf.
    """
    nested = collections.defaultdict(set)
    for text in texts:
        toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc")]
        frames, pending, parens = [], None, 0
        for i, t in enumerate(toks):
            nxt = toks[i + 1].text if i + 1 < len(toks) else ""
            in_class = frames and frames[-1][0] == "class" and parens == frames[-1][2]
            if t.kind == "id" and t.text in ("class", "struct", "union", "enum") and \
                    not (i and toks[i - 1].text in ("enum", "friend")):
                j = i + 1
                if t.text == "enum" and j < len(toks) and toks[j].text in ("class", "struct"):
                    j += 1
                if j < len(toks) and toks[j].kind == "id":
                    if in_class:
                        nested[frames[-1][1]].add(toks[j].text)
                    k = j + 1
                    if k < len(toks) and toks[k].text in ("{", ":", "final") and t.text != "enum":
                        pending = toks[j].text
            elif in_class and t.text == "using" and i + 2 < len(toks) and \
                    toks[i + 2].text == "=" and toks[i + 1].kind == "id":
                nested[frames[-1][1]].add(toks[i + 1].text)
            if t.text == "(":
                parens += 1
            elif t.text == ")":
                parens -= 1
            elif t.text == ";" and pending and parens == 0:
                pending = None
            elif t.text == "{":
                frames.append(("class" if pending else "block", pending or "", parens))
                pending = None
            elif t.text == "}" and frames:
                frames.pop()
    return nested


def local_scopes(text: str) -> dict:
    """Map a name -> line ranges of the braces (class bodies, function bodies, blocks) that
    declare a type or an alias with that name. A site of the name inside such a range
    names the local entity, not a namespace entity of the batch."""
    toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc", "str", "chr", "raw")]
    out = collections.defaultdict(list)
    stack, pending_ns = [], False          # entries: [is_namespace, start_line, names]
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t.kind == "id" and t.text == "namespace":
            pending_ns = True
        elif t.text == "{":
            stack.append([pending_ns, t.line, set()])
            pending_ns = False
        elif t.text == "}":
            if stack:
                is_ns, start, names = stack.pop()
                for name in names:
                    out[name].append((start, t.line))
        elif t.text in (";", "=", "(") and pending_ns:
            pending_ns = False
        if not stack or stack[-1][0] or nxt is None or nxt.kind != "id":
            continue
        if t.text == "using" and i + 2 < len(toks) and toks[i + 2].text == "=":
            stack[-1][2].add(nxt.text)
        elif t.text in ("struct", "class", "union", "enum") and \
                not (i and toks[i - 1].text in ("enum", "friend", "using")):
            name = nxt
            if t.text == "enum" and nxt.text in ("class", "struct") and i + 2 < len(toks):
                name = toks[i + 2]
            k = toks.index(name, i) + 1 if name.kind == "id" else len(toks)
            if k < len(toks) and toks[k].text in ("{", ":", ";", "final"):
                stack[-1][2].add(name.text)
    for name, span in template_parameters(toks):
        out[name].append(span)
    return out


CONTROL = frozenset({"if", "for", "while", "switch", "return", "sizeof", "alignof",
                     "decltype", "noexcept", "requires", "static_assert", "alignas"})


# words that can precede an expression, so `word name(` is not a declaration of name
NOT_A_TYPE = frozenset({"return", "co_return", "co_yield", "co_await", "throw", "else", "case",
                        "do", "new", "delete", "goto", "sizeof", "alignof", "typeid", "using",
                        "namespace", "struct", "class", "enum", "union", "typename",
                        "template", "operator", "public", "private", "protected", "if", "for",
                        "while", "switch", "decltype", "noexcept", "requires",
                        "static_assert", "and", "or", "not", "static_cast", "const_cast",
                        "reinterpret_cast", "dynamic_cast"})
# tokens before a '{' that opens a block of statements (a function body or a nested block)
BLOCK_LEAD = frozenset({")", "else", "do", "try", ";", "{", "}", "const", "noexcept",
                        "override", "final", "mutable"})


# tokens that end the stretch before a declaration: the start of a statement or of a
# for-init or condition
STATEMENT_START = frozenset({"{", "}", ";", "("})
# keywords that may precede the type of a declaration
DECL_SPECIFIERS = frozenset({"const", "constexpr", "constinit", "static", "volatile",
                             "unsigned", "signed", "long", "short", "inline", "thread_local",
                             "auto", "mutable", "register", "typename"})


def declares(toks, i: int) -> bool:
    """Whether identifier toks[i] is the declarator of a variable: the tokens between the start
    of its statement and it spell only a type (identifiers that are not keywords of an
    expression, `::`, balanced template arguments, and `*`, `&` or `&&`), at least one of
    them. `std::normal_distribution<double> step(0.0, s)` and `const auto step = ...` declare
    step; `-1 + i * spacing(n)`,
    `return step(t)` and `f(a, step(t))` do not."""
    k, angle, seen_type = i - 1, 0, False
    while k >= 0:
        tx, kind = toks[k].text, toks[k].kind
        if angle == 0 and tx in STATEMENT_START:
            break
        if tx in (">", ">>"):
            angle += 2 if tx == ">>" else 1
        elif tx == "<":
            if angle == 0:
                return False                   # a comparison, not template arguments
            angle -= 1
        elif tx == ",":
            if angle == 0:
                return False                   # an argument list, not a type
        elif tx in ("*", "&", "&&"):
            if angle == 0 and seen_type:
                return False                   # `a * b`: the operator follows an operand
        elif tx == "::":
            pass
        elif kind == "id":
            if tx in NOT_A_TYPE:
                return False
            if angle == 0 and (tx not in DECL_SPECIFIERS or tx == "auto"):
                seen_type = True               # `auto` is the placeholder type itself
        elif angle > 0 and kind in ("num", "number", "int", "lit"):
            pass                                # a non-type template argument
        else:
            return False
        k -= 1
    if angle != 0:
        return False
    return seen_type


def local_variable_scopes(text: str) -> dict:
    """Map a name -> line ranges where it names a variable declared in a block: from the
    declarator to the closing brace of the innermost enclosing block. Inside such a range an
    unqualified use of the name is the variable, not a namespace entity of the same name
    (`std::normal_distribution<double> step(0.0, s); x += step(rng);`). Member rows do not
    use it: inside a class, a member row renames a local of the same name together with its
    uses, which keeps the code consistent.

    A declarator is an identifier that follows a type (an identifier that is not a keyword of
    an expression, a closing '>', or '&', '&&' or '*' after one of these) and is followed by
    '(', '{', '=', ';', ',', '[' or ':'. Only declarators inside a block count, so the
    declarations of the entities themselves, at namespace or class scope, are not included."""
    toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc", "str", "chr", "raw")]
    n = len(toks)
    match, stack = {}, []
    for i, t in enumerate(toks):
        if t.text == "{":
            stack.append(i)
        elif t.text == "}" and stack:
            match[stack.pop()] = i
    out = collections.defaultdict(list)
    opened = []                                  # every open brace: (index, is_block)
    for i, t in enumerate(toks):
        if t.text == "{":
            is_block = i > 0 and toks[i - 1].text in BLOCK_LEAD
            opened.append((i, is_block))
            continue
        if t.text == "}":
            if opened:
                opened.pop()
            continue
        if t.kind != "id" or not opened or not opened[-1][1] or i == 0 or i + 1 >= n:
            continue
        if toks[i + 1].text not in ("(", "{", "=", ";", ",", "[", ":"):
            continue
        if toks[i + 1].text == ":" and i + 2 < n and toks[i + 2].text == ":":
            continue                             # name::member, not a declarator
        if not declares(toks, i):
            continue
        brace = opened[-1][0]
        end = match.get(brace)
        if end is None:
            continue
        out[t.text].append((t.line, toks[end].line))
    return out


def parameter_scopes(text: str) -> dict:
    """Map a name -> line ranges where it names a parameter of a function or a lambda: from
    the opening parenthesis of the parameter list to the closing brace of the body. Inside
    such a range the parameter hides a member or a namespace entity of the same name
    (`[this, i](const double& x) { ... x ... }` inside a class with a member `x`)."""
    toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc", "str", "chr", "raw")]
    n = len(toks)
    out = collections.defaultdict(list)
    for i, t in enumerate(toks):
        if t.text != "(" or i == 0:
            continue
        prev = toks[i - 1]
        operator = (i >= 2 and toks[i - 2].text == "operator") or \
            (prev.text == ")" and i >= 3 and toks[i - 2].text == "(" and
             toks[i - 3].text == "operator")         # operator+(...) and operator()(...)
        if not (operator or prev.text in ("]", ">") or
                (prev.kind == "id" and prev.text not in CONTROL)):
            continue
        depth, k = 0, i                               # the matching ')'
        while k < n:
            depth += {"(": 1, ")": -1}.get(toks[k].text, 0)
            if depth == 0:
                break
            k += 1
        if k >= n:
            continue
        j = k + 1                                     # specifiers up to the body
        nest = 0
        while j < n and toks[j].text not in ("{", ";", ":", "=", ",", "}", ")"):
            tx = toks[j].text                         # const noexcept(...) -> Type requires
            if tx in ("(", "<", "["):
                nest += 1
                q = j + 1
                while q < n and nest > 0:
                    nest += {"(": 1, "<": 1, "[": 1, ")": -1, ">": -1, "]": -1,
                             ">>": -2}.get(toks[q].text, 0)
                    q += 1
                j, nest = q, 0
                continue
            j += 1
        if j < n and toks[j].text == ":" and (j + 1 >= n or toks[j + 1].text != ":"):
            j += 1                                    # constructor: member initializers
            while j < n and toks[j].kind == "id" or (j < n and toks[j].text in ("::", "<")):
                while j < n and (toks[j].kind == "id" or toks[j].text == "::"):
                    j += 1
                if j < n and toks[j].text == "<":
                    depth = 0
                    while j < n:
                        depth += {"<": 1, ">": -1, ">>": -2}.get(toks[j].text, 0)
                        j += 1
                        if depth <= 0:
                            break
                if j >= n or toks[j].text not in ("(", "{"):
                    break
                close = {"(": ")", "{": "}"}[toks[j].text]
                opening, depth = toks[j].text, 0
                while j < n:
                    depth += {opening: 1, close: -1}.get(toks[j].text, 0)
                    j += 1
                    if depth == 0:
                        break
                if j < n and toks[j].text == ",":
                    j += 1
                    continue
                break
        if j >= n or toks[j].text != "{":
            continue
        depth, end = 0, j                             # the body's closing brace
        while end < n:
            depth += {"{": 1, "}": -1}.get(toks[end].text, 0)
            if depth == 0:
                break
            end += 1
        if end >= n:
            continue
        # parameter names: the last identifier of each top-level parameter, before any '='
        params, cur, nest = [], [], 0
        for tk in toks[i + 1:k]:
            if tk.text in ("(", "<", "[", "{"):
                nest += 1
            elif tk.text in (")", ">", "]", "}"):
                nest -= 1
            elif tk.text == ">>":
                nest -= 2
            if tk.text == "," and nest == 0:
                params.append(cur)
                cur = []
            else:
                cur.append(tk)
        params.append(cur)
        for prm in params:
            if "=" in [x.text for x in prm]:
                prm = prm[:[x.text for x in prm].index("=")]
            ids = [x for x in prm if x.kind == "id"]
            if len(ids) >= 2 and prm and prm[-1].kind == "id" \
                    and prm[-1].text not in CPP_KEYWORDS:
                out[prm[-1].text].append((t.line, toks[end].line))
    return out


def template_parameters(toks):
    """(name, (first line, last line)) for each template parameter: the parameter list and
    the declaration it introduces, up to the closing brace of its body or its ';'."""
    out = []
    for i, t in enumerate(toks):
        if t.text != "template" or i + 1 >= len(toks) or toks[i + 1].text != "<":
            continue
        depth, k, params, current = 0, i + 1, [], []
        while k < len(toks):
            x = toks[k].text
            if x in ("<", "("):
                depth += 1
                if depth > 1:
                    current.append(toks[k])
            elif x in (">", ")", ">>"):
                depth -= 2 if x == ">>" else 1
                if depth <= 0:
                    params.append(current)
                    break
                current.append(toks[k])
            elif x == "," and depth == 1:
                params.append(current)
                current = []
            else:
                current.append(toks[k])
            k += 1
        names = []
        for param in params:
            head = param
            for j, tk in enumerate(param):
                if tk.text == "=":
                    head = param[:j]
                    break
            ids = [tk for tk in head if tk.kind == "id" and tk.text not in ("typename", "class")]
            if ids and len(head) > 1 and head[-1].kind == "id":
                names.append(head[-1].text)
        # the declaration the list introduces ends at its body's '}' or at ';'
        j, end, depth = k + 1, None, 0
        while j < len(toks):
            x = toks[j].text
            if x == "{":
                depth += 1
            elif x == "}":
                depth -= 1
                if depth == 0:
                    end = toks[j].line
                    break
            elif x == ";" and depth == 0:
                end = toks[j].line
                break
            j += 1
        if end is not None:
            out += [(n, (t.line, end)) for n in names]
    return out


def blank_literals(text: str) -> str:
    """`text` with comments and string or character literals turned into spaces.

    Newlines stay, so line numbers and lengths are those of `text`. A label such as
    "fall_n.topological_dim" or a comment that mentions `.setup()` is not code."""
    pattern = re.compile(r'//[^\n]*|/\*.*?\*/|R"(?P<d>[^(\s]*)\(.*?\)(?P=d)"'
                         r'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
    return pattern.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


# a requires-expression starts after one of these; after anything else `requires (` opens
# the requires-clause of a declaration, whose braces are a function body
EXPRESSION_LEAD = re.compile(r"(?:[=(,!?:{]|&&|\|\||\breturn|\brequires)\s*$")


def requires_members(text: str) -> list[tuple[str, int]]:
    """Members named by requires-expressions and requires-clauses: (name, line).

    A member is named as `x.name`, `x->name` or `T::name`, a nested-name qualifier
    (`T::name::`) excepted. For a requires-expression the whole body counts. For a
    requires-clause only its parenthesized condition counts, never the function body
    that follows it."""
    code = blank_literals(text)
    found = []

    def balanced(i, opening, closing):
        depth, k = 0, i
        while k < len(code):
            if code[k] == opening:
                depth += 1
            elif code[k] == closing:
                depth -= 1
                if depth == 0:
                    return k + 1
            k += 1
        return len(code)

    for m in re.finditer(r"\brequires\b", code):
        k = m.end()
        while k < len(code) and code[k] in " \t\r\n":
            k += 1
        if k >= len(code) or code[k] not in "({":
            continue                                   # requires Concept<...>
        start = k
        if code[k] == "(":
            k = balanced(k, "(", ")")
            after = k
            while after < len(code) and code[after] in " \t\r\n":
                after += 1
            expression = bool(EXPRESSION_LEAD.search(code[max(0, m.start() - 40):m.start()]))
            if expression and after < len(code) and code[after] == "{":
                k = balanced(after, "{", "}")
        else:
            k = balanced(k, "{", "}")
        # { e } -> concept: the concept is not a member; blanked so offsets keep their line
        body = re.sub(r"\}\s*->\s*[\w:]+", lambda c: "}" + " " * (len(c.group(0)) - 1),
                      code[start:k])
        for n in re.finditer(r"(?:\.|->|::)\s*(?:template\s+)?([A-Za-z_]\w*)\b(?!\s*::)", body):
            found.append((n.group(1), text.count("\n", 0, start + n.start(1)) + 1))
    return found


def counts(text: str):
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    return (len(re.findall(r"\bconcept\s+\w+\s*=", body)),
            len(re.findall(r"\bstatic_assert\b", body)))


def namespace_moves(rows, alive):
    """Old namespace -> new namespace for the namespaces a batch empties.

    A namespace maps when every row whose scope it is moves to one and the same new
    namespace and nothing is declared in it any more (`alive`: the namespaces that still
    declare an entity). A namespace that keeps declarations does not map. One whose rows go
    to several namespaces maps to None: its aliases are removed, since every use through
    them is spelled in full, and a using-directive naming it is left for the compiler."""
    by_scope = collections.defaultdict(set)
    for r in rows:
        if r.kind in NAMESPACE_KINDS and not r.scope.startswith(("class:", "file:", "enum:")):
            by_scope[r.scope].add(r.new_ns)
    out = {}
    for scope, targets in by_scope.items():
        if not scope or scope in alive:
            continue
        if len(targets) == 1:
            (target,) = targets
            if target and target != scope:
                out[scope] = target
        else:
            out[scope] = None        # split: its aliases go, every use is spelled in full
    return out


def split_directives(text, rows, moves):
    """For each namespace the batch splits, the new namespaces a using-directive naming it
    must name in this file: those that receive a row whose old name the file uses, public
    namespace first (`using namespace geometry::cell;` -> `fall_n::geom` and, when the file
    calls a helper, `fall_n::geom::detail`)."""
    by_scope = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        if r.kind in NAMESPACE_KINDS and not r.scope.startswith(("class:", "file:", "enum:")):
            by_scope[r.scope][r.new_ns].add(r.old)
    words = set(re.findall(r"[A-Za-z_]\w*", text))
    out = {}
    for scope, target in (moves or {}).items():
        if target is None and scope in by_scope:
            targets = sorted(by_scope[scope], key=lambda t: (len(t), t))
            used = [t for t in targets if t and by_scope[scope][t] & words]
            out[scope] = used or targets[:1]
    return out


def rewrite_namespace_names(text, toks, moves, splits=None):
    """Edits that point namespace aliases and using-directives at the new namespace of an
    emptied one: `namespace alg = fall_n::algorithms;` -> `namespace alg = fall_n::optim;`.
    A using-directive naming a namespace the batch splits names each of its new namespaces
    that the file uses (`splits`, from split_directives), one directive per line."""
    splits = splits or {}
    edits = []
    code = code_tokens(toks)
    for pos, i in enumerate(code):
        t = toks[i]
        if t.text != "namespace" or pos + 1 >= len(code):
            continue
        if pos + 2 < len(code) and toks[code[pos + 2]].text == "=":
            k = pos + 3                                    # namespace A = chain;
        elif pos >= 1 and toks[code[pos - 1]].text == "using":
            k = pos + 1                                    # using namespace chain;
        else:
            continue
        names, start, end = [], None, None
        while k < len(code) and toks[code[k]].text != ";":
            tk = toks[code[k]]
            if tk.kind == "id":
                names.append(tk.text)
            elif tk.text != "::":
                names = []                                 # not a plain namespace chain
                break
            start = tk.start if start is None else start
            end = tk.start + len(tk.text)
            k += 1
        chain = "::".join(names)
        if names and chain in splits and splits[chain] and toks[code[pos - 1]].text == "using" \
                and k < len(code):
            lead = "::" if text[start:start + 2] == "::" else ""
            using = toks[code[pos - 1]].start
            indent = text[text.rfind("\n", 0, using) + 1:using]
            extra = "".join(f"\n{indent if not indent.strip() else ''}using namespace {lead}{t};"
                            for t in splits[chain][1:])
            edits.append((start, end, lead + splits[chain][0]))
            if extra:
                semi = toks[code[k]].start + 1
                edits.append((semi, semi, extra))
        elif names and chain in moves and moves[chain] is not None:
            lead = "::" if text[start:start + 2] == "::" else ""
            edits.append((start, end, lead + moves[chain]))
        elif names and chain in moves and toks[code[pos + 2]].text == "=" and k < len(code):
            # `namespace sq = split;`: apply.py spells every use through it in full
            first = t.start
            line_start = text.rfind("\n", 0, first) + 1
            stop = toks[code[k]].start + 1
            if not text[line_start:first].strip():
                first = line_start
                if text[stop:stop + 1] == "\n":
                    stop += 1
            edits.append((first, stop, ""))
    return edits


def rename_text(text: str, rel: str, rows: list[Row], forced=None, owners=None,
                nested=None, homes=None, moves=None):
    """Rename one file's text. Returns (new_text, per_row, ambiguous, errors).

    `owners` maps a member name to the classes that declare it (member_owners). With it, a
    member access `x.name` whose class is unknown is renamed only when no class outside the
    rows of this name declares it; otherwise the site is reported as ambiguous.
    `forced` maps (path, line, old) or (path, line, old, column) to the replacement text.
    `moves` maps an emptied namespace to its new one (namespace_moves); aliases and
    using-directives naming it follow. Each ambiguous site is (path, line, old, column).
    """
    forced = forced or {}
    moves = moves or {}
    nested = nested or {}
    by_old = collections.defaultdict(list)
    for r in rows:
        by_old[r.old].append(r)
    # a position forces its token even when no row names it (a lambda parameter that a
    # member rename caught, a member access the compiler never sees)
    wanted = set(by_old) | {k[2] for k in forced if k[0] == rel}
    per_row, ambiguous, errors = collections.Counter(), [], []
    segments = {seg for chain in moves for seg in chain.split("::")}
    if not (wanted | segments) & set(re.findall(r"[A-Za-z_]\w*", text)):
        return text, per_row, ambiguous, errors
    toks = tokenize(text)
    params = parameter_scopes(text)
    locals_ = local_variable_scopes(text)
    splits = split_directives(text, rows, moves) if moves else {}
    edits = rewrite_namespace_names(text, toks, moves, splits) if moves else []
    local = local_scopes(text)
    types = frozenset(r.old for r in rows if r.kind in ("type", "alias", "enum", "concept"))
    for site in walk(toks, wanted, preprocessor_lines(text), types):
        if splits:
            # a directive for a split namespace now names its new namespaces
            site.usings = list(site.usings) + [t for u in site.usings
                                               for t in splits.get(u, ())]
        t = toks[site.index]
        rs = by_old[t.text]
        key = (rel, t.line, t.text)
        col = t.start - text.rfind("\n", 0, t.start)          # 1-based, in characters
        hit = forced.get(key + (col,), forced.get(key))
        if hit is not None:
            edits.append((t.start, t.start + len(t.text), hit))
            continue
        ns_rows = [r for r in rs if r.kind in NAMESPACE_KINDS]
        mem_rows = [r for r in rs if r.kind in MEMBER_KINDS]
        file_rows = [r for r in rs if r.kind in FILE_KINDS and r.scope == "file:" + rel]
        if file_rows and not site.member_access and not site.qualifiers:
            # a row for the locals of this file renames them, parameters included; a local or a
            # template parameter is never reached through `.`, `->` or `::`
            edits.append((t.start, t.start + len(t.text), file_rows[0].new))
            per_row[file_rows[0].id] += 1
            continue
        if (ns_rows or mem_rows) and not site.qualifiers and not site.member_access \
                and any(a <= t.line <= b for a, b in params.get(t.text, ())):
            continue                               # a parameter of the enclosing function
        if ns_rows and not mem_rows and not site.qualifiers and not site.member_access \
                and any(a <= t.line <= b for a, b in locals_.get(t.text, ())):
            continue                               # a local variable hides a namespace entity
        if mem_rows and not ns_rows and t.text in QUALIFIER_NAMESPACES:
            nxt = next((x for x in toks[site.index + 1:]
                        if x.kind not in ("ws", "lc", "bc")), None)
            if nxt is not None and nxt.text == "::":
                continue                           # `mesh::Cell` names the namespace mesh,
                                                   # not a member called mesh
        if mem_rows:
            covered = {r.scope.split(":", 1)[1].split("::")[-1] for r in mem_rows}
            row = resolve_member(
                mem_rows, site, EXTERNAL_MEMBERS,
                lambda r: owners is None or bool(owners.get(r.old, set()) - covered),
                owners)
            if row:
                edits.append((t.start, t.start + len(t.text), row.new))
                per_row[row.id] += 1
                continue
        if ns_rows and not mem_rows and not site.qualifiers and \
                any(a <= t.line <= b for a, b in local.get(t.text, ())):
            continue                               # a local type or alias of a block or class
        if ns_rows and not site.member_access and not mem_rows and (
                (site.qualifiers and t.text in nested.get(site.qualifiers[-1], ()))
                or (not site.qualifiers and
                    any(t.text in nested.get(c, ()) for c in site.classes))):
            continue                               # a type nested in a class, not the entity
        if ns_rows and not mem_rows and not site.qualifiers and not site.member_access \
                and owners is not None and t.text not in site.classes \
                and any(c in owners.get(t.text, ()) for c in site.classes):
            continue                               # a member of the enclosing class (a
                                                   # constructor is the class's own name)
        if ns_rows and not mem_rows and site.template_qualified:
            continue                               # a member of a class template
        if ns_rows and not site.member_access:
            row = resolve(ns_rows, site, homes)
            if row is FOREIGN:
                continue
            if row:
                if site.declares:
                    # a declaration keeps its leaf form; it must already sit in the
                    # target namespace (the wrap commit of the batch puts it there)
                    if row.new_ns and site.ns != row.new_ns:
                        errors.append(f"{rel}:{t.line}: {t.text} is declared in "
                                      f"'{site.ns}', not in '{row.new_ns}'; wrap first")
                    edits.append((t.start, t.start + len(t.text), row.new_leaf))
                else:
                    start = toks[site.qual_start].start
                    hidden = owners is not None and row.new_leaf not in site.classes \
                        and any(c in owners.get(row.new_leaf, ()) for c in site.classes)
                    # (inside class X the bare X is the injected class name: the same entity)
                    edits.append((start, t.start + len(t.text), spell(row, site, hidden)))
                per_row[row.id] += 1
                continue
        if ns_rows or mem_rows:
            ambiguous.append((rel, t.line, t.text, col))
    # comments, for rows with docs=comments
    doc_rows = {r.old: r for r in rows if r.docs == "comments"}
    if doc_rows:
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, doc_rows)) + r")\b")
        for t in toks:
            if t.kind in ("lc", "bc"):
                new = pattern.sub(lambda m: doc_rows[m.group(1)].new_leaf, t.text)
                if new != t.text:
                    edits.append((t.start, t.start + len(t.text), new))
    if not edits:
        return text, per_row, ambiguous, errors
    edits.sort(key=lambda e: (e[0], -e[1]))       # a qualified chain wins over its parts
    out, last = [], 0
    for a, b, s in edits:
        if a < last:
            continue                               # part of a chain already replaced
        out.append(text[last:a])
        out.append(s)
        last = b
    out.append(text[last:])
    new_text = "".join(out)
    if new_text != text and counts(new_text) != counts(text):
        errors.append(f"{rel}: concept or static_assert count changed")
    return new_text, per_row, ambiguous, errors


DEFAULT_PATHS = ["src", "include", "tests", "examples", "bench", "perf", "tools"]
SOURCE_SUFFIXES = (".hh", ".h", ".hpp", ".cpp", ".cc")


# Third-party files kept in the tree as they were released; no tool rewrites them.
VENDORED = frozenset({"tests/support/doctest.h"})


def source_files(root: pathlib.Path, paths=None) -> list[pathlib.Path]:
    """The files a batch walks: top-level sources of the root and everything under paths,
    without the vendored third-party files."""
    files = sorted(root.glob("*.cpp")) + sorted(root.glob("*.hh"))
    for p in paths or DEFAULT_PATHS:
        q = root / p
        if q.is_dir():
            files += sorted(q.rglob("*"))
    return [f for f in files if f.suffix in SOURCE_SUFFIXES
            and f.relative_to(root).as_posix() not in VENDORED]


def read_positions(path) -> dict:
    """Forced positions: (path, line, old[, column]) -> new."""
    forced = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for p in csv.DictReader(fh):
            col = (p.get("column") or "").strip()
            key = (p["path"], int(p["line"]), p["old"]) + ((int(col),) if col else ())
            forced[key] = p["new"]
    return forced


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--positions", help="CSV path,line,old,new[,column] forcing sites")
    ap.add_argument("--ambiguous-out", help="write every ambiguous site to this CSV")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--requires-warn", action="store_true",
                    help="report requires-expressions that name a renamed member as warnings; "
                         "use only with a branch census recorded before and after the batch")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    rows = load_rows(root / args.table if not pathlib.Path(args.table).is_absolute()
                     else args.table, args.batch)
    if not rows:
        print(f"no rows for batch {args.batch}")
        return 2
    adl = [r for r in rows if "[adl]" in r.note]
    if adl:
        rows = [r for r in rows if r not in adl]
        print(f"  note    {len(adl)} rows name an argument-dependent customization point "
              f"(wrap.py moves the overload, uses stay unqualified): "
              f"{', '.join(sorted({r.old for r in adl}))}")
    # a target with an UpperCamel last segment is a class, unless the entity stays in its
    # namespace (GaussLegendre, GaussLobatto and GaussRadau are namespaces)
    deferred = [r for r in rows if r.kind in NAMESPACE_KINDS and is_class_scope(r.new_ns)
                and r.new_ns != r.scope]
    if deferred:
        rows = [r for r in rows if r not in deferred]
        print(f"  note    {len(deferred)} rows move into a class (interface steps of W13), "
              f"left out: {', '.join(r.old for r in deferred[:8])}"
              + (" ..." if len(deferred) > 8 else ""))
    unapproved = [r.id for r in rows if r.approved.lower() not in ("yes", "y", "1", "true")]
    if unapproved and args.write:
        print(f"refusing to write: {len(unapproved)} rows not approved ({unapproved[:5]} ...)")
        return 2

    files = source_files(root, args.paths)

    # --- checks before writing ---
    errors, warnings = [], []
    by_old = collections.defaultdict(list)
    for r in rows:
        by_old[r.old].append(r)
    for old, rs in by_old.items():
        keys = [(r.kind in MEMBER_KINDS, r.scope) for r in rs]
        if len(set(keys)) != len(keys):
            errors.append(f"{old}: two rows with the same scope")
        if len(rs) > 1 and any(not r.scope for r in rs if r.kind in MEMBER_KINDS):
            errors.append(f"{old}: member rows without class scope")
        for r in rs:
            if r.kind in MEMBER_KINDS and old in EXTERNAL_MEMBERS:
                warnings.append(f"{old}: also an external member; only qualified and "
                                f"in-class sites are renamed")
    decl_names = declared_names(files)
    entity_kinds_all = {"type", "concept", "alias", "enum", "function", "namespace", "constant"}
    homes = collections.defaultdict(set)
    for name, decls in decl_names.items():
        for kind, scope in decls:
            if kind in entity_kinds_all:
                homes[name].add("" if scope == "(global)" else scope)
    moves = namespace_moves(rows, set().union(*homes.values()) if homes else set())
    owners = member_owners(f.read_text(encoding="utf-8", errors="replace") for f in files)
    nested = nested_types(f.read_text(encoding="utf-8", errors="replace") for f in files)
    entity_kinds = {"type", "concept", "alias", "enum", "function", "namespace", "constant"}
    member_kinds = {"function", "field", "private_field", "member_alias"}
    renamed_away = {r.old for r in rows}
    for r in rows:
        if r.new_leaf == r.old or r.kind in FILE_KINDS or r.new_leaf in renamed_away:
            continue
        decls = decl_names.get(r.new_leaf, set())
        kinds = {k for k, _ in decls}
        if r.kind in NAMESPACE_KINDS:
            # a declaration that lookup inside the target namespace reaches would be hidden
            # or captured; one in an unrelated namespace is a different entity
            near = sorted({f"{k} in '{s}'" for k, s in decls
                           if k in entity_kinds and related(s, r.new_ns)})
            if near and r.kind == "function" and "overload" in r.note.lower() and \
                    all(k == "function" for k, s in decls if related(s, r.new_ns)):
                warnings.append(f"{r.id} {r.old} -> {r.new}: joins the overload set "
                                f"({'; '.join(near)}), as its note says")
            elif near and "clash checked" in r.note.lower():
                warnings.append(f"{r.id} {r.old} -> {r.new}: {r.new_leaf} is already declared "
                                f"({'; '.join(near)}); accepted by the row's note")
            elif near:
                errors.append(f"{r.id} {r.old} -> {r.new}: {r.new_leaf} is already declared "
                              f"({'; '.join(near)}); free it first")
        elif r.kind in MEMBER_KINDS and kinds & member_kinds:
            warnings.append(f"{r.id} {r.old} -> {r.new_leaf}: the new name is already a member "
                            f"somewhere; check for overload capture")
    # a template parameter that already carries the new name of a type row shadows the
    # renamed type in its template (`template <Family Family>` compiles and reads badly)
    type_rows = {r.old: r for r in rows if r.kind in ("type", "alias", "enum", "concept")
                 and r.new_leaf != r.old}
    if type_rows:
        by_new = collections.defaultdict(list)
        for r in type_rows.values():
            by_new[r.new_leaf].append(r)
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace")
            olds = {o for o in type_rows if o in text}
            if not olds:
                continue
            toks = [t for t in tokenize(text) if t.kind not in ("ws", "lc", "bc")]
            for name, (first, _last) in template_parameters(toks):
                for r in by_new.get(name, ()):
                    if r.old in olds:
                        warnings.append(f"{f.relative_to(root).as_posix()}:{first}: template "
                                        f"parameter {name} takes the new name of {r.old}; "
                                        f"rename the parameter (N17)")
    forced = read_positions(args.positions) if args.positions else {}

    # --- substitution ---
    renamed_members = {r.old for r in rows if r.kind in MEMBER_KINDS and r.old != r.new_leaf}
    changed, ambiguous, per_row = {}, [], collections.Counter()
    post_errors = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        with open(f, encoding="utf-8", errors="replace", newline="") as fh:
            text = fh.read()
        new_text, counts_f, amb, errs = rename_text(text, rel, rows, forced, owners, nested,
                                                    homes, moves)
        per_row.update(counts_f)
        ambiguous += amb
        post_errors += errs
        if new_text != text:
            changed[f] = new_text
        # a requires-expression that still names a member this batch renames would now
        # test a member that no longer exists, and its branch would flip without an error
        for name, line in sorted(set(requires_members(new_text))):
            if name in renamed_members:
                msg = (f"{rel}:{line}: requires-expression still names {name}, which this "
                       f"batch renames; check that branch")
                (warnings if args.requires_warn else post_errors).append(msg)
    if args.ambiguous_out:
        with open(args.ambiguous_out, "w", encoding="utf-8", newline="\n") as fh:
            out = csv.writer(fh, lineterminator="\n")
            out.writerow(["path", "line", "column", "old"])
            out.writerows([a[0], a[1], a[3], a[2]] for a in ambiguous)

    print(f"batch {args.batch}: rows {len(rows)}  files changed {len(changed)}  "
          f"sites renamed {sum(per_row.values())}  ambiguous sites {len(ambiguous)}")
    for e in errors:
        print("  error   " + e)
    for w in sorted(set(warnings)):
        print("  warning " + w)
    for e in post_errors:
        print("  post    " + e)
    for a in ambiguous[:40]:
        print(f"  ambiguous {a[0]}:{a[1]} {a[2]}")
    if len(ambiguous) > 40:
        print(f"  ... {len(ambiguous) - 40} more ambiguous sites")
    untouched = [r.id for r in rows if per_row[r.id] == 0]
    if untouched:
        print(f"  rows with no site: {', '.join(untouched[:20])}")
    if errors or post_errors:
        return 1
    if args.write:
        for f, text in changed.items():
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        print(f"wrote {len(changed)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
