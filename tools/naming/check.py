#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check C++ identifiers against the fall_n naming rules (docs/dev/style.md, rules N1-N33).

The scanner is lexical. It strips comments and literals, tracks namespace and class
scopes by braces and the access of class members by their labels, and classifies
declarations: namespaces, types, concepts, aliases (an alias in a function body or a
block is a local alias), enumerations and enumerators, template parameters (type or
value), functions and their parameters, fields, local variables, constants and macros.
Function and local-variable detection is heuristic, which is enough for a report and for
the debt ratchet. It does not replace a compiler. String literals are read only for the
retired option and file prefixes (RETIRED_PREFIXES).

Modes
  default      print a summary and exit 0
  --strict     exit 1 when a finding is not listed in tools/naming/exceptions.toml,
               or when an exception is never used
  --csv FILE   write every finding as CSV
  --write-debt write tools/naming/debt.csv (findings on private members and locals)

Scope by path
  - The vendored third-party files (VENDORED) are not read.
  - GLOBAL and N22 hold under include/ only: tests and examples are user code, with their
    helpers at global scope, in anonymous namespaces or in the test namespaces.
  - Under tests/, the doctest-style assertion macros (CHECK_*, REQUIRE_*) keep their names,
    and the test namespaces fall_n::test and fall_n_test are accepted (N1).
  - A file under tests/<ns>/, and an example or a test outside the namespace directories
    (tests/api) that names <ns>, may use the vocabulary bound to namespace <ns>: `local` in
    tests/fe2/, a backend word in tests/petsc/.
  - An explicit instantiation (`template class X<A>;`) and a specialization of a std
    template (`struct std::formatter<T>`) declare no name.
  - Notation symbols (NOTATION_SYMBOLS, rule N13) are names, not constants or variables in
    the wrong case.
  - A header under include/fall_n/<ns>/ declares its namespace entities in fall_n::<ns>,
    its detail namespace or one of the closed subnamespaces [PLACE]; a qualified
    definition (`void A::f()`, `struct util::Labels<E>`) declares nothing new.

Usage
  py -3.12 tools/naming/check.py [--root DIR] [--paths src tests ...] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import re
import sys
import tomllib

# --- rule data -------------------------------------------------------------------------

NAMESPACES = {"util", "petsc", "optim", "math", "gauss", "geom", "mesh", "bc", "kin", "mat",
              "rc", "elem", "xfem", "solve", "io", "fe2"}
SUBNAMESPACES = {"beam", "shell", "truss", "msh", "vtk", "bordered", "history", "detail"}
ROOT_NOUNS = {"Model", "Element", "FiniteElement", "Material", "Node", "Domain"}
RESERVED = {"Vec", "Mat", "IS", "DM", "KSP", "SNES", "TS", "PC", "Tao", "Matrix", "Vector",
            "Array", "Map", "Ref", "Index", "near", "far", "small", "DOMAIN", "ERROR", "IN",
            "OUT"}
FORBIDDEN_WORDS = {"legacy", "new", "old", "v2", "fase", "plan", "reboot", "canonical",
                   "representative", "promoted", "guarded", "probe", "publication", "thesis",
                   "campaign", "audit", "catalog", "falln"}
FORBIDDEN_ABBREV = {"GP", "TL", "UL", "LM", "RVE", "Elem"}
PHRASE_WORDS = {"and", "for", "from", "with", "to"}
RETIRED_VOCAB = {"settings": "Options", "config": "Options", "outcome": "Result",
                 "assessment": "Result", "diagnostics": "Report", "summary": "Result",
                 "subscale": "local", "submodel": "local", "evolver": "local",
                 "upscaling": "homogenization"}
# plan B2: retired roots found inside any identifier, also across word boundaries
# (SubModelSolver, sub_models_, AffineSectionSubscaleModel), with the word that replaces them
RETIRED_ROOTS = {"submodel": "local", "subscale": "local", "upscal": "homogenization"}
# plan B2: retired words of type names (types, aliases, concepts, template parameters)
RETIRED_TYPE_WORDS = {"relation": "Law"}
RETIRED_TYPE_PAIRS = {("constitutive", "site"): "Instance",
                      ("constitutive", "handle"): "Material"}
# plan B2: retired prefixes of option strings and file names, read inside string literals
RETIRED_PREFIXES = {"nlsub_": "local_"}
TYPE_KINDS = {"type", "enum", "concept", "alias", "member_alias", "local_alias", "tparam"}
BACKEND_WORDS = {"petsc", "vtk", "eigen", "mumps", "snes", "ksp", "tao"}
KEEP_TOKENS = ("MITC4", "MITC9", "MITC16", "2D", "3D", "J2", "CmaEs")
# N33: the operators of the discrete problem keep their symbol inside snake_case names: the
# stiffness (add_K_T, assemble_K_0), the mass and the damping (assemble_M, assemble_C)
STIFFNESS = re.compile(r"(?:(?<=_)|^)(?:K(?:_(?:T|0|e|sig))?|M|C)(?=_|$)")
STIFFNESS_WORDS = {("K", "T"), ("K", "0"), ("K", "e"), ("K", "sig")}
# D24: a parameter that only selects a constitutive space is Space, not a policy
SPACE_PARAMS = {"MaterialPolicy", "BeamPolicy", "ShellPolicy"}
# N13: symbols of the notation page (docs/reference/notation.md) and of the laws, which code
# writes as the literature does; the stiffness symbols of N33 are read by STIFFNESS
NOTATION_SYMBOLS = frozenset({
    "xi", "eta", "zeta", "N", "dN", "dNdX", "J", "detJ", "w", "dV", "u", "u_e", "du",
    "F", "detF", "C", "E_gl", "eps", "B", "B_nl", "sigma", "S", "P", "tau", "D",
    "E", "nu", "G", "lam", "mu", "rho", "fc", "fy", "Ec", "Es", "sigma_o", "tau_o",
    "alpha", "dgamma", "d", "delta_n", "delta_t", "M", "f_int", "f_ext", "r", "R",
    "t", "dt", "beta", "gamma", "alpha_m", "alpha_f", "omega", "gp", "n_gp",
    "R0",                                   # Menegotto-Pinto curvature parameter R_0
})

# Third-party files kept in the tree as they were released; no tool checks or rewrites them.
VENDORED = frozenset({
    "tests/support/doctest.h",
})
LIBRARY_ROOT = "include/"
TESTS_ROOT = "tests/"
# the doctest-style assertion macros of tests/support/check.hh keep the doctest spelling
TEST_ASSERTION_MACRO = re.compile(r"^(CHECK|REQUIRE)_")
# namespaces of the test helpers: fall_n::test (tests/support) and fall_n_test (compile checks)
TEST_NAMESPACES = {"test", "fall_n_test"}

CPP_KEYWORDS = set("""alignas alignof and and_eq asm auto bitand bitor bool break case catch char
char8_t char16_t char32_t class compl concept const consteval constexpr constinit const_cast
continue co_await co_return co_yield decltype default delete do double dynamic_cast else enum
explicit export extern false float for friend goto if inline int long mutable namespace new
noexcept not not_eq nullptr operator or or_eq private protected public register
reinterpret_cast requires return short signed sizeof static static_assert static_cast struct
switch template this thread_local throw true try typedef typeid typename union unsigned using
virtual void volatile wchar_t while xor xor_eq override final import module""".split())

LIMITS = {  # kind: (hard max, soft max needing an exception)
    "type": (24, 20), "concept": (24, 20), "alias": (24, 20), "enum": (24, 20),
    "function": (24, 24), "field": (20, 20), "enumerator": (16, 16),
    "private_field": (24, 20), "local": (16, 16), "constant": (24, 24), "macro": (32, 32),
    "tparam": (20, 20), "member_alias": (24, 20), "local_alias": (24, 20),
}
# kinds that a header places in a namespace (PLACE); members, locals and parameters follow
# the entity that holds them
PLACED_KINDS = {"type", "enum", "concept", "alias", "function", "constant", "global"}
# value types that a template parameter can take besides the lower-case ones (size_t, int)
VALUE_TYPES = {"PetscInt", "PetscReal", "PetscScalar", "PetscBool"}

SNAKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*_?$")
UPPER_CAMEL = re.compile(r"^[A-Z][A-Za-z0-9]*$")
# camelCase: a lower-case start followed by a capital (nPoints, xCoordinates, yValues_)
CAMEL = re.compile(r"^[a-z][a-z0-9]*[A-Z]")
# a T suffix after a lower-case letter (ModelT, IntegratorT)
T_SUFFIX = re.compile(r"[a-z]T$")
# notation symbols (docs/reference/notation.md): K_e, dNdX, B_nl, T_sigma, dN_I_deta, detJ
NUMERIC_SYMBOL = re.compile(r"^[A-Za-z]{1,4}\d?(_[A-Za-z0-9]{1,6}){0,2}$")


def split_words(name: str) -> list[str]:
    """Split snake_case and UpperCamel names into words; acronyms such as 3D stay whole."""
    core = name.strip("_")
    if "_" in core:
        parts = [w for w in core.split("_") if w]
        words = []
        for w in parts:
            if words and (words[-1], w) in STIFFNESS_WORDS:
                words[-1] += "_" + w
            else:
                words.append(w)
        return words
    words: list[str] = []
    rest = core
    while rest:
        for tok in KEEP_TOKENS:
            if rest.startswith(tok):
                words.append(tok)
                rest = rest[len(tok):]
                break
        else:
            m = re.match(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+\d*|[A-Z]+\d*|\d+[A-Za-z]?", rest)
            if not m:
                words.append(rest)
                break
            words.append(m.group(0))
            rest = rest[m.end():]
    return words


# --- lexing ----------------------------------------------------------------------------

STRIP = re.compile(
    r'R"(?P<d>[^(\s]{0,16})\((?:.|\n)*?\)(?P=d)"'       # raw string
    r'|"(?:\\.|[^"\\\n])*"'                             # string
    r"|'(?:\\.|[^'\\\n])+'"                             # char
    r"|//[^\n]*"                                         # line comment
    r"|/\*(?:.|\n)*?\*/",                                # block comment
)
TOKEN = re.compile(r"[A-Za-z_]\w*|::|->|\d[\w.']*|[{}()\[\];<>=,:*&~.#]|\S")


def blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def lex(text: str):
    """Yield (token, line) for code and a list of (macro, line) from #define lines."""
    text = STRIP.sub(blank, text)
    macros = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*define\s+(\w+)", s)
            if m:
                macros.append((m.group(1), i + 1))
            # continuation lines of a directive, read before each line is blanked
            j = i
            continued = line.rstrip().endswith("\\")
            lines[i] = ""
            while continued and j + 1 < len(lines):
                j += 1
                continued = lines[j].rstrip().endswith("\\")
                lines[j] = ""
    tokens = []
    for i, line in enumerate(lines):
        for m in TOKEN.finditer(line):
            tokens.append((m.group(0), i + 1))
    return tokens, macros


# --- scanning --------------------------------------------------------------------------

Finding = collections.namedtuple("Finding", "path line kind name scope rule detail")
# Where a declaration stands, parallel to Scanner.decls:
#   top        kind of the innermost frame: ns, class or block
#   qualified  the declarator is qualified (`void A::f()`, `struct util::Labels<E>`)
#   type_word  for a parameter, the last word of its type or constraint (`Objective` in
#              `Objective Objective`); "" when there is none
#   value      for a template parameter, True when it is a value and not a type
Where = collections.namedtuple("Where", "top qualified type_word value",
                               defaults=("ns", False, "", False))


class Scanner:
    def __init__(self, path: str, tokens, macros):
        self.path, self.toks, self.macros = path, tokens, macros
        self.decls: list[tuple[str, str, int, str]] = []   # kind, name, line, scope
        self.where: list[Where] = []                       # one per declaration

    def add(self, kind, name, line, frames, **where):
        """Record a declaration with the frame it stands in."""
        top = frames[-1][0] if frames else "ns"
        self.decls.append((kind, name, line, self.scope_name(frames)))
        self.where.append(Where(top=top, **where))

    def scope_name(self, frames) -> str:
        parts = [f[1] for f in frames if f[0] == "ns"]
        return "::".join(p for p in parts if p) or "(global)"

    def scan(self):
        t = self.toks
        n = len(t)
        # (kind, name) for ns and block, (kind, name, access) for class: the access of the
        # members that follow, set by the class key and changed by the access labels
        frames: list[tuple] = []
        pending: tuple | None = None            # frame to push on the next '{'
        stmt: list[tuple[str, int]] = []
        i = 0
        while i < n:
            tok, line = t[i]
            nxt = t[i + 1][0] if i + 1 < n else ""
            top = frames[-1][0] if frames else "ns"

            if top == "class" and tok in ("public", "private", "protected") and nxt == ":":
                # an access label changes the access of the members after it; the statement
                # that follows it is read as any other
                frames[-1] = (frames[-1][0], frames[-1][1], tok)
                stmt = []
                i += 2
                continue
            if tok == "template" and nxt == "<":
                i = self.template_params(i + 1, frames)
                continue
            if tok == "namespace":
                j, names = i + 1, []
                while j < n and (t[j][0] not in "{;="):
                    if re.match(r"[A-Za-z_]\w*$", t[j][0]) and t[j][0] != "inline":
                        names.append(t[j][0])
                    j += 1
                if j < n and t[j][0] == "{":
                    for nm in names:
                        self.add("namespace", nm, line, frames)
                    pending = ("ns", "::".join(names))
                elif j < n and t[j][0] == "=":       # namespace alias
                    pass
                i = j
                continue
            if tok in ("class", "struct", "union"):
                if i > 0 and t[i - 1][0] == "template":
                    i += 1                              # `template class X<A>;` instantiates
                    continue
                # a specialization of a std template (`struct std::formatter<T>`) opens a
                # class and declares no name of fall_n
                std_specialization = nxt == "std" and i + 2 < n and t[i + 2][0] == "::"
                name, j, qualified = self.type_name(i + 1)
                if name and t[i - 1][0] != "enum":
                    # definition or forward declaration; parentheses inside the template
                    # arguments of the head (`struct A : B<(n * 2)>`, `struct F<R(A)>`) are
                    # skipped, elsewhere they end the search
                    k = self.class_head_end(j)
                    if k < n and t[k][0] in "{;":
                        if t[i - 1][0] != "friend" and not std_specialization:
                            self.add("type", name, line, frames, qualified=qualified)
                        if t[k][0] == "{":
                            pending = ("class", name, "private" if tok == "class" else "public")
                        i = k
                        continue
            if tok == "enum" and i > 0 and t[i - 1][0] == "using":
                i += 1                                  # `using enum E;` declares nothing
                continue
            if tok == "enum":
                j = i + 1
                if j < n and t[j][0] in ("class", "struct"):
                    j += 1
                name, j, qualified = self.type_name(j)
                if name:
                    self.add("enum", name, line, frames, qualified=qualified)
                k = j
                while k < n and t[k][0] not in "{;":
                    k += 1
                if k < n and t[k][0] == "{":
                    k = self.enumerators(k + 1, frames)
                i = k
                continue
            if tok == "concept" and re.match(r"[A-Za-z_]\w*$", nxt):
                self.add("concept", nxt, line, frames)
            if tok == "using" and re.match(r"[A-Za-z_]\w*$", nxt) and i + 2 < n \
                    and t[i + 2][0] == "=":
                # an alias inside a function body or a block is a local alias: it names a
                # type (N3) but declares nothing outside its block
                kind = {"class": "member_alias", "block": "local_alias"}.get(top, "alias")
                self.add(kind, nxt, line, frames)

            if tok == "{" and not pending and self.brace_init(stmt):
                # `Type name{...}`: a variable or field with a brace initializer, not a
                # scope. Record it and skip the initializer.
                self.statement(stmt + [("=", line)], frames)
                depth = 0
                while i < n:
                    depth += {"{": 1, "}": -1}.get(t[i][0], 0)
                    if depth == 0:
                        break
                    i += 1
                stmt = []
                i += 1
                continue
            if tok == "{":
                frames.append(pending or ("block", ""))
                if not pending and top in ("ns", "class"):
                    self.function_from_stmt(stmt, frames[:-1])
                pending = None
                stmt = []
            elif tok == "}":
                if frames:
                    frames.pop()
                stmt = []
            elif tok == ";":
                self.statement(stmt, frames)
                stmt = []
            else:
                stmt.append((tok, line))
            i += 1

        for name, line in self.macros:
            self.decls.append(("macro", name, line, "(preprocessor)"))
            self.where.append(Where(top="ns"))

    NOT_DECLARATOR = {"else", "do", "try", "const", "noexcept", "override", "final",
                      "mutable", "return", "requires", "constexpr", "consteval"}

    @classmethod
    def brace_init(cls, stmt) -> bool:
        """True when the statement before a '{' reads `Type name`, so the brace is an
        initializer and not a body or a scope."""
        toks = [s[0] for s in stmt]
        if len(toks) < 2 or "(" in toks or "=" in toks or ":" in toks:
            return False
        name, prev = toks[-1], toks[-2]
        if not re.match(r"[A-Za-z_]\w*$", name) or name in CPP_KEYWORDS \
                or name in cls.NOT_DECLARATOR:
            return False
        if toks[0] in ("namespace", "enum", "class", "struct", "union", "extern", "template",
                       "throw", "return", "co_return", "co_yield", "case", "new", "delete",
                       "using", "typedef", "friend", "static_assert"):
            return False
        return bool(re.match(r"[A-Za-z_]\w*$", prev)) and prev not in cls.NOT_DECLARATOR \
            or prev in (">", "*", "&", "::")

    def type_name(self, j):
        t, n = self.toks, len(self.toks)
        while j < n:
            if t[j][0] == "[" and j + 1 < n and t[j + 1][0] == "[":      # [[attribute]]
                while j < n and not (t[j][0] == "]" and j + 1 < n and t[j + 1][0] == "]"):
                    j += 1
                j += 2
            elif t[j][0] == "alignas" and j + 1 < n and t[j + 1][0] == "(":
                d = 0
                while j < n:
                    d += (t[j][0] == "(") - (t[j][0] == ")")
                    j += 1
                    if d == 0 and t[j - 1][0] == ")":
                        break
            else:
                break
        if j < n and re.match(r"[A-Za-z_]\w*$", t[j][0]) and t[j][0] not in CPP_KEYWORDS:
            name = t[j][0]
            qualified = False
            while j + 2 < n and t[j + 1][0] == "::":      # Outer::Inner definitions
                name = t[j + 2][0]
                j += 2
                qualified = True
            return name, j + 1, qualified
        return None, j, False

    def class_head_end(self, j):
        """Index of the first `{ ; ( = )` after a class name, outside template arguments."""
        t, n = self.toks, len(self.toks)
        depth, k = 0, j
        while k < n:
            tok = t[k][0]
            if tok == "<":
                depth += 1
            elif tok == ">" and depth > 0:
                depth -= 1
            elif tok == "(" and depth > 0:
                d2 = 0
                while k < n:
                    d2 += (t[k][0] == "(") - (t[k][0] == ")")
                    if d2 == 0:
                        break
                    k += 1
            elif tok in ("{", ";", "(", "=", ")"):
                break
            k += 1
        return k

    def template_params(self, j, frames):
        """Record template parameters; return the index after the closing '>'."""
        t, n = self.toks, len(self.toks)
        depth, k, start = 0, j, j
        while k < n:
            if t[k][0] == "<":
                depth += 1
            elif t[k][0] == ">":
                depth -= 1
                if depth == 0:
                    break
            elif t[k][0] in ("(", "{"):
                # default argument with parentheses or braces: skip it balanced
                opener = t[k][0]
                close = ")" if opener == "(" else "}"
                d2 = 1
                k += 1
                while k < n and d2:
                    if t[k][0] == opener:
                        d2 += 1
                    elif t[k][0] == close:
                        d2 -= 1
                    k += 1
                continue
            k += 1
        params = t[start + 1:k]
        depth = 0
        for idx, (tok, line) in enumerate(params):
            if tok == "<":
                depth += 1
            elif tok == ">":
                depth -= 1
            if depth != 0:
                continue
            after = params[idx + 1][0] if idx + 1 < len(params) else ","
            if re.match(r"[A-Za-z_]\w*$", tok) and tok not in CPP_KEYWORDS and \
                    after in (",", "=", "...") and idx > 0:
                prev = params[idx - 1][0]
                if prev in ("class", "typename", "...") or re.match(r"[A-Za-z_]\w*$", prev) \
                        or prev in (">", "::"):
                    # the word before the name, past a pack ellipsis: class or typename for
                    # a type, a concept (UpperCamel) for a constrained type, else a value type
                    word = prev
                    if word == "..." and idx > 1:
                        word = params[idx - 2][0]
                    value = bool(re.match(r"[A-Za-z_]\w*$", word)) and \
                        word not in ("class", "typename") and \
                        (not word[0].isupper() or word in VALUE_TYPES)
                    constraint = word if word[:1].isupper() and word not in VALUE_TYPES else ""
                    self.add("tparam", tok, line, frames, type_word=constraint, value=value)
        return k + 1

    def enumerators(self, k, frames):
        t, n = self.toks, len(self.toks)
        expect = True
        depth = 0
        while k < n and not (t[k][0] == "}" and depth == 0):
            tok, line = t[k]
            if tok in "({":
                depth += 1
            elif tok in ")}":
                depth -= 1
            elif depth == 0 and tok == ",":
                expect = True
            elif expect and depth == 0 and re.match(r"[A-Za-z_]\w*$", tok):
                self.add("enumerator", tok, line, frames + [("class", "", "public")])
                expect = False
            k += 1
        return k + 1

    def function_from_stmt(self, stmt, frames):
        """A '{' at namespace or class scope that opens a function body."""
        self.function_names(stmt, frames)

    def function_names(self, stmt, frames):
        toks = [s[0] for s in stmt]
        if "(" not in toks:
            return
        p = toks.index("(")
        if p == 0:
            return
        name = toks[p - 1]
        if name in CPP_KEYWORDS or not re.match(r"[A-Za-z_]\w*$", name):
            return
        if p >= 2 and toks[p - 2] in ("operator", "~", ".", "->", "=", "return", ","):
            return
        if toks[0] in ("static_assert", "return", "using", "typedef"):
            return
        if p >= 3 and toks[p - 2] == "::":
            k = p - 3
            if toks[k] == ">":                       # Name<Args>::Name(
                depth = 0
                while k >= 0:
                    depth += {">": 1, "<": -1}.get(toks[k], 0)
                    if depth == 0:
                        break
                    k -= 1
                k -= 1
            if k >= 0 and toks[k] == name:
                self.parameters(stmt, p, frames)
                return                               # out-of-class constructor
        cls = [f[1] for f in frames if f[0] == "class"]
        if cls and name == cls[-1]:
            self.parameters(stmt, p, frames)
            return                                   # constructor
        if p == 1 and not cls:
            return                                   # macro call or bare expression
        self.parameters(stmt, p, frames)
        self.add("function", name, stmt[p - 1][1], frames,
                 qualified=p >= 2 and toks[p - 2] == "::")

    def parameters(self, stmt, p, frames):
        """Record the named parameters of the parameter list that opens at stmt[p]."""
        groups, cur, depth = [], [], 0
        for tok, line in stmt[p + 1:]:
            if tok in "([{":
                depth += 1
            elif tok in ")]}":
                if depth == 0:
                    break
                depth -= 1
            elif tok == "," and depth == 0 and not self.open_angle(cur):
                groups.append(cur)
                cur = []
                continue
            cur.append((tok, line))
        groups.append(cur)
        for group in groups:
            toks = [g[0] for g in group]
            if "=" in toks:                          # default argument
                group, toks = group[:toks.index("=")], toks[:toks.index("=")]
            while toks and toks[-1] == "]" and "[" in toks:   # array declarator
                cut = len(toks) - 1 - toks[::-1].index("[")
                group, toks = group[:cut], toks[:cut]
            if len(toks) < 2 or "(" in toks:
                continue                             # unnamed, or a function declarator
            name, prev = toks[-1], toks[-2]
            if not re.match(r"[A-Za-z_]\w*$", name) or name in CPP_KEYWORDS:
                continue
            if not (re.match(r"[A-Za-z_]\w*$", prev) or prev in (">", "*", "&", "...")) or \
                    prev in CPP_KEYWORDS - {"auto", "int", "double", "float", "bool", "char",
                                            "long", "short", "unsigned", "signed", "const",
                                            "volatile"}:
                continue
            # the type, past cv-qualifiers and declarators; `const IS` alone is unnamed
            base = [w for w in toks[:-1] if w not in ("*", "&", "...", "const", "volatile")]
            if not base:
                continue
            # the type word counts only when it is written unqualified, so that the parameter
            # hides it (`Objective objective` is fine, `std::filesystem::path path` hides nothing)
            word = base[-1] if re.match(r"[A-Za-z_]\w*$", base[-1]) and \
                (len(base) < 2 or base[-2] != "::") else ""
            self.add("param", name, group[-1][1], frames, type_word=word)

    @staticmethod
    def open_angle(toks) -> bool:
        """True when the tokens of a parameter so far leave a template argument list open
        (`std::map<int, double> m`), read before any default argument."""
        depth = 0
        for tok, _ in toks:
            if tok == "=":
                return False
            depth += {"<": 1, ">": -1}.get(tok, 0)
        return depth > 0

    def statement(self, stmt, frames):
        if not stmt:
            return
        toks = [s[0] for s in stmt]
        top = frames[-1][0] if frames else "ns"
        if top == "block" and len(toks) > 2 and toks[0] == "for" and toks[1] == "(":
            stmt, toks = stmt[2:], toks[2:]          # the init-statement of a for loop
        first = toks[0]
        if first in ("*", "&", "(") or "using" in toks:
            return                                   # an expression, or a using with requires
        if first in ("using", "typedef", "friend", "static_assert", "return", "namespace",
                     "template", "concept", "enum", "class", "struct", "union", "public",
                     "private", "protected", "delete", "throw", "goto", "break", "continue"):
            return
        if top in ("ns", "class") and "(" in toks:
            eq = toks.index("=") if "=" in toks else len(toks)
            if toks.index("(") < eq:
                self.function_names(stmt, frames)
                return
        # variable declaration: last identifier before = { [ ; :
        cut = len(toks)
        for mark in ("=", "{", "[", ":"):
            if mark in toks:
                cut = min(cut, toks.index(mark))
        head = toks[:cut]
        if top == "block" and "(" in head:
            return
        if len(head) < 2:
            return
        name = head[-1]
        prev = head[-2]
        if not re.match(r"[A-Za-z_]\w*$", name) or name in CPP_KEYWORDS:
            return
        if not (re.match(r"[A-Za-z_]\w*$", prev) or prev in (">", "*", "&", "::")):
            return
        if prev in ("return", "case", "goto", "delete", "new", "throw", "co_return", "else"):
            return
        if top == "block" and prev in ("::",):
            return
        is_const = "constexpr" in head or ("static" in head and "const" in head)
        line = stmt[len(head) - 1][1]
        if top == "class":
            # a member with a trailing underscore is checked as private unless an access
            # label or the class key makes it public; a public one is a field (N12)
            public = len(frames[-1]) > 2 and frames[-1][2] == "public"
            kind = "private_field" if name.endswith("_") and not public else "field"
            if is_const:
                kind = "constant"
        elif top == "ns":
            kind = "constant" if is_const else "global"
        else:
            kind = "local"
        self.add(kind, name, line, frames, qualified=prev == "::")


# --- rules -----------------------------------------------------------------------------

def snake(name: str) -> bool:
    """True for snake_case, reading the stiffness symbols of N33 as words."""
    return bool(SNAKE.match(STIFFNESS.sub("k", name)))


def symbol(name: str) -> bool:
    """True for a notation symbol (N13) or a stiffness symbol (N33)."""
    return name in NOTATION_SYMBOLS or bool(STIFFNESS.fullmatch(name))


def path_namespaces(rel: str, text: str) -> frozenset[str]:
    """Namespaces whose bound vocabulary a file may use without being inside them: a file
    under tests/<ns>/ reads as namespace <ns>; an example, and a test outside the namespace
    directories (tests/api), read as every namespace of the closed list that they name
    (`fe2::`, `fall_n::fe2`, `<fall_n/fe2/...>`)."""
    parts = rel.split("/")
    if parts[0] == "tests" and len(parts) > 2 and parts[1] in NAMESPACES:
        return frozenset({parts[1]})
    if parts[0] in ("tests", "examples"):
        named = set(re.findall(r"(?<![\w:])([a-z][a-z0-9]*)::", text))
        named |= set(re.findall(r"\bfall_n(?:::|/)([a-z][a-z0-9]*)", text))
        return frozenset(named & NAMESPACES)
    return frozenset()


def home_namespace(path: str) -> str | None:
    """Namespace of a header under include/fall_n/<ns>/, or None for any other file."""
    parts = path.split("/")
    if len(parts) > 3 and parts[:2] == ["include", "fall_n"] and parts[2] in NAMESPACES:
        return parts[2]
    return None


def at_home(scope: str, home: str) -> bool:
    """True when `scope` is fall_n::<home>, its detail or a closed subnamespace below it."""
    parts = scope.split("::")
    return parts[:2] == ["fall_n", home] and all(p in SUBNAMESPACES for p in parts[2:])


def check(kind: str, name: str, scope: str, path: str, context=frozenset(), where=Where()):
    """Yield (rule, detail) for one declaration of the file `path` (relative to the root);
    `context` holds the namespaces whose vocabulary the file may use (path_namespaces);
    `where` tells where the declaration stands (Scanner.where)."""
    words = split_words(name)
    lower = [w.lower() for w in words]
    hard, soft = LIMITS.get(kind, (24, 24))
    numeric = kind in ("local", "field", "function", "private_field", "param") and \
        NUMERIC_SYMBOL.match(name.rstrip("_")) and not snake(name)
    library = path.startswith(LIBRARY_ROOT)
    in_tests = path.startswith(TESTS_ROOT)
    home = home_namespace(path)

    if kind == "namespace":
        allowed = NAMESPACES | SUBNAMESPACES | {"fall_n"}
        if in_tests:
            allowed = allowed | TEST_NAMESPACES
        if name not in allowed:
            yield "N1", "namespace outside the closed list"
        return
    if kind == "macro":
        if in_tests and TEST_ASSERTION_MACRO.match(name):
            return                                   # doctest-style assertion of the tests
        if re.search(r"_(HH|H|HPP)_?$", name):
            yield "N21", "include guard; use #pragma once"
        elif library and not name.startswith("FALL_N_"):
            yield "N22", "macro without FALL_N_ prefix"
        return

    if library and scope == "(global)" and \
            kind in ("type", "enum", "concept", "alias", "global"):
        yield "GLOBAL", "declared outside namespace fall_n"
    if home and kind in PLACED_KINDS and where.top == "ns" and not where.qualified and \
            not at_home(scope, home):
        yield "PLACE", f"declared in {scope}, outside fall_n::{home} of its directory"
    if len(name) > hard:
        yield "LEN", f"{len(name)} > {hard}"
    elif len(name) > soft:
        yield "LEN?", f"{len(name)} > {soft} needs an exception"
    if len(words) > 3 and not numeric:
        yield "WORDS", f"{len(words)} words"
    if any(w in PHRASE_WORDS for w in lower[1:-1]) or \
       (kind in ("function", "local", "field", "private_field") and
            any(w in PHRASE_WORDS for w in lower[1:])):
        yield "PHRASE", "identifier reads as a phrase"
    bad = sorted(set(lower) & FORBIDDEN_WORDS)
    if bad:
        yield "FORBIDDEN", ",".join(bad)
    abbr = sorted(set(words) & FORBIDDEN_ABBREV)
    if abbr:
        yield "ABBREV", ",".join(abbr)
    retired = {RETIRED_VOCAB[w] for w in lower if w in RETIRED_VOCAB}
    flat = name.lower().replace("_", "")
    retired |= {new for root, new in RETIRED_ROOTS.items() if root in flat}
    if kind in TYPE_KINDS:
        retired |= {RETIRED_TYPE_WORDS[w] for w in lower if w in RETIRED_TYPE_WORDS}
        retired |= {new for pair, new in RETIRED_TYPE_PAIRS.items()
                    if any(tuple(lower[k:k + 2]) == pair for k in range(len(lower) - 1))}
    if retired:
        yield "VOCAB", "use " + ",".join(sorted(retired))
    if name in RESERVED:
        yield "N24", "reserved name"
    if kind in ("type", "enum", "concept", "alias") and "local" in lower and \
            "fe2" not in scope and "fe2" not in context:
        yield "VOCAB", "local names the fine-scale model, only inside fe2"

    if kind in ("type", "enum", "concept", "alias"):
        if not UPPER_CAMEL.match(name):
            yield "CASE", "types are UpperCamel"
        if kind == "concept" and re.search(r"(Concept|Like|Policy|T)$", name):
            yield "N6", "concept suffix"
        if name in ROOT_NOUNS and scope not in ("fall_n", "(global)"):
            yield "N2", "root noun declared inside a namespace"
        last = scope.split("::")[-1]
        if last in NAMESPACES and lower and lower[0] == last:
            yield "N2", "name repeats its namespace"
        if T_SUFFIX.search(name):
            yield "N3", "T suffix; name the role"
    elif kind == "local_alias":
        # a type name of a block: UpperCamel role words (N3, N32), or <noun>_type like the
        # member alias it mirrors (N19); no T suffix
        if not (UPPER_CAMEL.match(name) or (snake(name) and name.endswith("_type"))):
            yield "CASE", "local aliases are UpperCamel or end in _type"
        if T_SUFFIX.search(name):
            yield "N3", "T suffix; name the role"
    elif kind == "member_alias":
        if name == "type":
            return                                   # the member of a trait (std idiom)
        if not (name.endswith("_type") or UPPER_CAMEL.match(name)):
            yield "N19", "member aliases end in _type"
        if T_SUFFIX.search(name):
            yield "N19", "T suffix; use _type"
    elif kind == "tparam":
        if T_SUFFIX.search(name):
            yield "N17", "template parameter with T suffix"
        if name in SPACE_PARAMS:
            yield "N17", "selects a constitutive space; use Space (D24)"
        if where.type_word and name == where.type_word:
            yield "N17", "parameter named like its concept"
        if where.value and CAMEL.match(name) and not symbol(name):
            yield "CASE", "value parameters are snake_case"
    elif kind == "param":
        if where.type_word and name == where.type_word:
            yield "N14", "parameter named like its type"
        if CAMEL.match(name) and not numeric and not symbol(name):
            yield "CASE", "parameters are snake_case or a notation symbol"
    elif kind in ("function",):
        if not snake(name) and not numeric:
            yield "CASE", "functions are snake_case"
        if name.startswith("get_"):
            yield "N9", "accessor with get_"
        parts = set(scope.split("::")) | set(context)
        if "petsc" not in parts and (set(lower) & BACKEND_WORDS) - parts:
            yield "N7", "backend name in a function name"
    elif kind in ("field", "enumerator", "global"):
        if not snake(name) and not (numeric and kind == "field") and \
                not (symbol(name) and kind != "enumerator"):
            yield "CASE", f"{kind}s are snake_case"
        if kind == "field" and name.endswith("_"):
            yield "N12", "public data member with a trailing underscore"
    elif kind == "private_field":
        if not snake(name) and not numeric:
            yield "CASE", "private fields are snake_case with a trailing underscore"
    elif kind == "constant":
        if not symbol(name) and \
                (re.match(r"^k[A-Z]", name) or re.match(r"^[A-Z][A-Z0-9_]+$", name)):
            yield "N15", "constants are snake_case without k or CAPS"
    elif kind == "local" and not numeric and not symbol(name):
        if not snake(name):
            yield "CASE", "locals are snake_case or a notation symbol"


# --- driver ----------------------------------------------------------------------------

PUBLIC_KINDS = {"namespace", "type", "enum", "concept", "alias", "member_alias", "function",
                "field", "enumerator", "constant", "macro", "tparam", "global"}
DEBT_KINDS = {"private_field", "local", "local_alias", "param"}


def retired_prefixes(text: str):
    """Yield (line, prefix, replacement) for each retired prefix (RETIRED_PREFIXES) that
    starts a word inside a string literal: `"nlsub_"`, `"/nlsub_{}"`, `"-nlsub_snes_type"`."""
    for m in STRIP.finditer(text):
        literal = m.group(0)
        if not literal.startswith(('"', 'R"')):
            continue
        for prefix, new in RETIRED_PREFIXES.items():
            for k in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(prefix), literal):
                yield text.count("\n", 0, m.start() + k.start()) + 1, prefix, new


def build_tree(rel: pathlib.PurePath) -> bool:
    """True for a file inside a build directory (build, build-*, _deps) of the tree; a file
    whose own name starts with build, such as mesh/building.hh, is read."""
    return any(part.startswith("build") or part == "_deps" for part in rel.parts[:-1])


def module_of(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] == "src" and len(parts) > 2:
        return "src/" + parts[1]
    if parts[0] in ("src", "tests", "tools", "examples", "bench", "perf", "include"):
        return parts[0]
    return "root"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--paths", nargs="*", default=None)
    ap.add_argument("--csv")
    ap.add_argument("--write-debt", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args(argv)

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
             and not build_tree(f.relative_to(root))
             and not any(x in f.as_posix() for x in args.exclude)
             and f.relative_to(root).as_posix() not in VENDORED]

    exc_path = root / "tools/naming/exceptions.toml"
    exceptions = []
    if exc_path.exists():
        exceptions = tomllib.loads(exc_path.read_text(encoding="utf-8")).get("exception", [])
    used = set()

    def excused(kind, name, scope, rule, rel):
        """An exception matches when every key it gives matches the finding."""
        for idx, e in enumerate(exceptions):
            if e.get("rule") != rule:
                continue
            if "name" in e and e["name"] != name:
                continue
            if "kind" in e and e["kind"] != kind:
                continue
            if "scope" in e and not scope.endswith(e["scope"]):
                continue
            if "path" in e and not pathlib.PurePosixPath(rel).match(e["path"]):
                continue
            used.add(idx)
            return True
        return False

    findings: list[Finding] = []
    seen = set()
    decl_count = collections.Counter()
    for f in files:
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8", errors="replace")
        tokens, macros = lex(text)
        sc = Scanner(rel, tokens, macros)
        sc.scan()
        context = path_namespaces(rel, text)
        for (kind, name, line, scope), where in zip(sc.decls, sc.where):
            key = (rel, kind, name, scope)
            if key not in seen:
                seen.add(key)
                decl_count[kind] += 1
            # a name is reported once per file and scope for each rule, at its first finding;
            # where it stands (a parameter's type, a qualified definition) varies by site
            for rule, detail in check(kind, name, scope, rel, context, where):
                if key + (rule,) in seen or excused(kind, name, scope, rule, rel):
                    continue
                seen.add(key + (rule,))
                findings.append(Finding(rel, line, kind, name, scope, rule, detail))
        for line, prefix, new in retired_prefixes(text):
            key = (rel, "string", prefix, "", "VOCAB")
            if key in seen or excused("string", prefix, "", "VOCAB", rel):
                continue
            seen.add(key)
            findings.append(Finding(rel, line, "string", prefix, "", "VOCAB",
                                    f"retired prefix in a string; use {new}"))
        # N21: one main type per header, named like the file
        if f.suffix == ".hh":
            types = [d[1] for d in sc.decls if d[0] in ("type", "enum", "concept", "alias")]
            if types and f.stem not in types and not f.stem.islower():
                findings.append(Finding(rel, 1, "file", f.stem, "", "N21",
                                        "file not named after a type it declares"))

    unused = [exceptions[k] for k in range(len(exceptions)) if k not in used]

    by_rule = collections.Counter(x.rule for x in findings)
    by_kind = collections.Counter(x.kind for x in findings)
    by_module = collections.Counter(module_of(x.path) for x in findings)
    names_by_rule = collections.defaultdict(set)
    for x in findings:
        names_by_rule[x.rule].add(x.name)

    print(f"files {len(files)}  declarations {sum(decl_count.values())}  "
          f"findings {len(findings)}  distinct names {len({x.name for x in findings})}")
    print("declarations by kind: " + ", ".join(f"{k} {v}" for k, v in decl_count.most_common()))
    print("\nfindings by rule (distinct names):")
    for r, c in by_rule.most_common():
        print(f"  {r:10s} {c:6d}  ({len(names_by_rule[r])})")
    print("\nfindings by kind:")
    for k, c in by_kind.most_common():
        print(f"  {k:14s} {c:6d}")
    print("\nfindings by module:")
    for m, c in by_module.most_common():
        print(f"  {m:28s} {c:6d}")
    if unused:
        print("\nunused exceptions: " + ", ".join(
            f"{e.get('name', e.get('scope', '*'))}/{e['rule']}" for e in unused))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(Finding._fields)
            w.writerows(sorted(findings))
    if args.write_debt:
        debt = sorted(x for x in findings if x.kind in DEBT_KINDS)
        out = root / "tools/naming/debt.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(("path", "kind", "name", "rule"))
            w.writerows(sorted({(x.path, x.kind, x.name, x.rule) for x in debt}))
        print(f"\nwrote {out.relative_to(root)} ({len(debt)} rows)")

    if args.strict and (findings or unused):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
