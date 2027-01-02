#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Write or check the umbrella headers of include/fall_n (plan section A2).

Every namespace directory include/fall_n/<ns>/ has an umbrella header include/fall_n/<ns>.hh
that includes each public header of the namespace: every header under <ns>/ outside a
detail/ directory. The headers come in dependency order (a header after the headers of the
same namespace that it includes), with ties in alphabetical order. include/fall_n/fall_n.hh
includes the core headers at the top of include/fall_n/ and the umbrellas of the core
namespaces; rc, xfem, fe2 and optim are included apart.

An umbrella keeps its documentation block: the tool rewrites only the include lines after
it. A namespace without an umbrella gets one with the summary of SUMMARY below. kin.hh and
solve.hh are written by hand (solve.hh also includes the model and the analysis engines,
kin.hh one detail header): the tool checks them and never rewrites them.

Usage
  py -3.12 tools/umbrellas.py --check   exit 1 when an umbrella misses a public header,
                                        includes a file that does not exist, or (for the
                                        umbrellas the tool writes) lists its headers in
                                        another order than --write would
  py -3.12 tools/umbrellas.py --write   rewrite the include lines of every umbrella
"""
import argparse
import pathlib
import re
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[1]
INC = ROOT / "include" / "fall_n"
CORE_NAMESPACES = ["util", "petsc", "math", "gauss", "geom", "mesh", "bc", "kin", "mat",
                   "elem", "solve", "io"]
APART = ["rc", "xfem", "fe2", "optim"]
SUMMARY = {
    "util": "utilities: the message log, timers, index helpers and small containers",
    "petsc": "PETSc support: owned handles, error checks, the session, element matrices and "
             "degree-of-freedom numbering",
    "optim": "metaheuristics: the cultural algorithm, CMA-ES and their search spaces",
    "math": "tensors, strain and stress measures, Lagrange bases and static condensation",
    "gauss": "quadrature rules: Gauss-Legendre, Gauss-Lobatto, Gauss-Radau and simplex rules",
    "geom": "points, vertices, integration points, reference cells and section shapes",
    "mesh": "cells bound to nodes, the PETSc DMPlex mesh, the Gmsh reader and the mesh "
            "generators",
    "bc": "loads and constraints: patterns, prescribed values, time functions, "
          "accelerograms, node selectors and cyclic protocols",
    "kin": "kinematic formulations of continua, beams and shells",
    "solve": "analysis engines, controls, continuation and step adaptation",
    "mat": "constitutive spaces, laws, material points and fiber sections",
    "rc": "reinforced concrete: column and beam specifications, sections, confinement and "
          "bond",
    "elem": "element kernels: continuum, truss, beams and shells, material points and "
            "sections, and the frame builder",
    "xfem": "the cracked continuum: level sets, crack planes, enriched degrees of freedom, "
            "the enriched element, cohesive laws and bars that cross a crack",
    "io": "output: VTK exporters, recorders, queries and output schemas",
    "fe2": "two-scale analysis: the coupled model, bridges, sites, local models, "
           "homogenization and relaxation",
}
HAND = {"kin", "solve"}
# Headers that need an optional dependency, with the macro that the build defines when it was
# found. An umbrella includes them behind it.
OPTIONAL = {"fall_n/BucklingAnalysis.hh": "FALL_N_WITH_SLEPC",
            "fall_n/ModalAnalysis.hh": "FALL_N_WITH_SLEPC"}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](fall_n/[^>"]+)[>"]', re.M)


def public_headers(ns):
    base = INC / ns
    out = []
    for p in sorted(base.rglob("*.hh")):
        rel = p.relative_to(INC.parent).as_posix()      # fall_n/<ns>/...
        if "/detail/" in rel:
            continue
        out.append(rel)
    return out


def dependency_order(headers):
    deps = {}
    for h in headers:
        text = (INC.parent / h).read_text(encoding="utf-8", errors="replace")
        deps[h] = {d for d in INCLUDE.findall(text) if d in headers and d != h}
    order, done = [], set()

    def visit(h, stack):
        if h in done:
            return
        if h in stack:
            return  # a cycle: keep the alphabetical position
        for d in sorted(deps[h]):
            visit(d, stack | {h})
        done.add(h)
        order.append(h)

    for h in sorted(headers):
        visit(h, frozenset())
    return order


def include_line(header):
    line = f"#include <{header}>"
    macro = OPTIONAL.get(header)
    return line if macro is None else f"#if defined({macro})\n{line}\n#endif"


def umbrella_text(path, title, includes):
    lines = [include_line(h) for h in includes]
    if path.exists():
        text = path.read_text(encoding="utf-8")
        first = re.search(r'^[ \t]*#[ \t]*include', text, re.M)
        head = text[:first.start()] if first else text.rstrip("\n") + "\n\n"
    else:
        body = "\n".join("/// " + line for line in textwrap.wrap(title, 92))
        head = "#pragma once\n\n/// \\file\n" + body + "\n\n"
    return head + "\n".join(lines) + "\n"


def wanted():
    files = {}
    for ns in sorted(SUMMARY):
        if not (INC / ns).is_dir():
            continue
        title = f"Umbrella header of fall_n::{ns}, {SUMMARY[ns]}. It declares nothing itself."
        incs = dependency_order(public_headers(ns))
        files[INC / f"{ns}.hh"] = (title, incs)
    core = sorted(p.relative_to(INC.parent).as_posix() for p in INC.glob("*.hh")
                  if p.stem not in set(SUMMARY) | {"fall_n"})
    core_order = dependency_order(core)
    umbrellas = [f"fall_n/{ns}.hh" for ns in CORE_NAMESPACES]
    title = ("Umbrella header of the core of fall_n: Domain, Node, Material, Element, "
             "FiniteElement, Model, the analyses, the error type, the version and the "
             "umbrellas of util, petsc, math, gauss, geom, mesh, bc, kin, mat, elem, solve and "
             "io. The namespaces rc, xfem, fe2 and optim have their own umbrellas and are "
             "included apart.")
    files[INC / "fall_n.hh"] = (title, ["fall_n/version.hh"] + core_order + umbrellas)
    return files


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = ap.parse_args()
    bad = 0
    for path, (title, incs) in wanted().items():
        if args.write:
            if path.stem not in HAND:
                path.write_text(umbrella_text(path, title, incs), encoding="utf-8",
                                newline="\n")
            continue
        have = path.read_text(encoding="utf-8") if path.exists() else ""
        listed = set(INCLUDE.findall(have))
        missing = [h for h in incs if h not in listed]
        if missing:
            bad += 1
            print(f"{path.relative_to(ROOT).as_posix()}: missing {', '.join(missing)}")
        elif path.stem not in HAND and have != umbrella_text(path, title, incs):
            bad += 1
            print(f"{path.relative_to(ROOT).as_posix()}: includes out of order; run --write")
    # every include of every umbrella names an existing header (version.hh is generated)
    for path in list(INC.glob("*.hh")):
        if path.stem not in set(SUMMARY) | {"fall_n"}:
            continue
        for h in INCLUDE.findall(path.read_text(encoding="utf-8")):
            if h != "fall_n/version.hh" and not (INC.parent / h).exists():
                bad += 1
                print(f"{path.relative_to(ROOT).as_posix()}: includes missing {h}")
    if args.check:
        print("umbrellas: ok" if not bad else f"umbrellas: {bad} problem(s)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
