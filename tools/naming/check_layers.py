#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that headers include only their own layer or lower layers.

Each namespace is a layer with a rank (docs/dev/style.md, section on layers). A header may
include headers of its own namespace or of a lower rank. Before the files move, the layer
of each header comes from tools/naming/destinations.csv. After the move, it comes from the
path include/fall_n/<namespace>/.

The report lists upward edges, cycles between namespaces, edges into headers that will be
deleted or leave the library, and headers with no layer. Exit code 1 in --strict mode when
any upward edge or cycle remains.

Usage
  py -3.12 tools/naming/check_layers.py [--root DIR] [--strict] [--edges FILE]
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import re
import sys

RANK = {ns: r for r, ns in enumerate(
    ["util", "petsc", "optim", "math", "gauss", "geom", "mesh", "bc", "kin", "mat", "rc",
     "elem", "xfem", "model", "solve", "io", "fe2", "all"])}
# Quoted includes and the angle-bracket includes of the library (<fall_n/...>).
INCLUDE = re.compile(r'^\s*#\s*include\s+(?:"([^"]+)"|<(fall_n/[^>]+)>)', re.M)
# Layer of the headers at the root of include/fall_n/: the root nouns live in the layer of
# their namespace (Domain, Node and DofMap in mesh, Material in mat, Element and FiniteElement in
# elem), the analyses in solve, the error type and the version in util (every layer may
# include them), and fall_n.hh includes every layer. The umbrella <ns>.hh belongs to its
# namespace.
ROOT = {"Domain.hh": "mesh", "Node.hh": "mesh", "DofMap.hh": "mesh", "Material.hh": "mat",
        "Element.hh": "elem", "FiniteElement.hh": "elem", "Model.hh": "model", "LinearAnalysis.hh": "solve",
        "NonlinearAnalysis.hh": "solve", "DynamicAnalysis.hh": "solve",
        "ExplicitAnalysis.hh": "solve", "ModalAnalysis.hh": "solve",
        "BucklingAnalysis.hh": "solve", "fall_n.hh": "all",
        "version.hh": "util", "Error.hh": "util"}


def load_layers(root: pathlib.Path):
    """Map each header (path relative to src/ or include/fall_n/) to (namespace, status)."""
    layers = {}
    inc = root / "include" / "fall_n"
    if inc.is_dir():
        for p in inc.rglob("*.hh"):
            rel = p.relative_to(inc).as_posix()
            head = rel.split("/")[0]
            if "/" in rel:
                ns = head if head in RANK else "model"
            else:
                ns = ROOT.get(rel, rel[:-3] if rel[:-3] in RANK else "model")
            layers["include:" + rel] = (ns, "public")
    table = root / "tools" / "naming" / "destinations.csv"
    if table.exists():
        for r in csv.DictReader(open(table, encoding="utf-8")):
            layers["src:" + r["current_file"]] = (r["namespace"], r["status"])
    return layers


def resolve(root, src_file: pathlib.Path, target: str):
    for base in (src_file.parent, root, root / "src", root / "include"):
        p = (base / target).resolve()
        if p.is_file():
            return p
    return None


def key_of(root, p: pathlib.Path):
    for prefix, base in (("include:", root / "include" / "fall_n"), ("src:", root / "src")):
        try:
            return prefix + p.relative_to(base.resolve()).as_posix()
        except ValueError:
            continue
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--edges", help="write every resolved edge as CSV")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root).resolve()
    layers = load_layers(root)

    edges, upward, into_gone, unknown = [], [], [], set()
    for k, (ns, status) in sorted(layers.items()):
        if ns == "-" or status in ("delete", "leaves"):
            continue
        base = root / ("include/fall_n" if k.startswith("include:") else "src")
        f = base / k.split(":", 1)[1]
        if not f.exists():
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        for m in INCLUDE.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            p = resolve(root, f, m.group(1) or m.group(2))
            if p is None:
                continue
            dk = key_of(root, p)
            if dk is None or dk not in layers:
                if dk and not dk.startswith("src:validation/"):
                    unknown.add(dk)
                continue
            dns, dstatus = layers[dk]
            if dns == "-" or dstatus in ("delete", "leaves"):
                into_gone.append((k, line, dk, dstatus))
                continue
            edges.append((k, line, ns, dk, dns))
            if RANK[dns] > RANK[ns]:
                upward.append((k, line, ns, dk, dns))

    graph = collections.defaultdict(set)
    for _, _, a, _, b in edges:
        if a != b:
            graph[a].add(b)
    cycles = strongly_connected(graph)

    print(f"headers with a layer {sum(1 for v in layers.values() if v[0] != '-')}  "
          f"edges {len(edges)}  upward {len(upward)}  cycles {len(cycles)}  "
          f"edges into deleted or leaving headers {len(into_gone)}  "
          f"headers without a layer {len(unknown)}")
    for k, line, ns, dk, dns in upward:
        print(f"  upward  {k}:{line} [{ns}] -> {dk} [{dns}]")
    for c in cycles:
        print("  cycle   " + " -> ".join(sorted(c)))
    for k, line, dk, st in into_gone:
        print(f"  gone    {k}:{line} -> {dk} ({st})")
    for u in sorted(unknown):
        print(f"  unknown {u}")
    if args.edges:
        with open(args.edges, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(("from", "line", "from_ns", "to", "to_ns"))
            w.writerows(edges)
    return 1 if args.strict and (upward or cycles) else 0


def strongly_connected(graph):
    """Tarjan's algorithm; returns components with more than one namespace."""
    index, low, stack, on, out = {}, {}, [], set(), []
    counter = [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in graph.get(v, ()):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on.discard(w)
                comp.add(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(comp)

    for v in list(graph):
        if v not in index:
            visit(v)
    return out


if __name__ == "__main__":
    sys.exit(main())
