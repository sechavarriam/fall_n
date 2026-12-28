#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

r"""Write docs/reference/name-map.md, the map from the snapshot names to the names of the release.

The input is the renaming table tools/naming/renames.csv, applied in the batch order of
tools/naming/applied.txt, and the header map tools/naming/destinations.csv. A name that two
batches renamed (first moved into its namespace, then given its final name) appears once, from
its snapshot spelling to its final one. The page lists the public kinds (types, aliases,
concepts, enumerations, enumerators, functions, constants and members) and leaves out locals,
template parameters, names that end in a detail namespace, and names that no header under
include/ spells any more. A row counts whether its docs column is code (the code only) or
comments (the comments as well). Members and enumerators keep the class or
enumeration that owns them.

--check writes nothing: it compares the page with the file in the tree and exits 1 when they
differ, so that CI notices a table that changed without the page.

Usage
  py -3.12 tools/name_map.py [--root DIR] [--check]
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys

PAGE = "docs/reference/name-map.md"
KINDS = {
    "type": "Types",
    "alias": "Aliases",
    "concept": "Concepts",
    "enum": "Enumerations",
    "enumerator": "Enumerators",
    "function": "Functions",
    "constant": "Constants",
    "member": "Members",
}
SCOPED = {"member", "enumerator"}
WORD = re.compile(r"[A-Za-z_]\w*")


def leaf(name: str) -> str:
    """Last component of a qualified name."""
    return name.split("::")[-1]


def batch_order(root: pathlib.Path, rows) -> list[str]:
    """Batches in the order of applied.txt, then any other batch of the table."""
    applied = [line.strip() for line in
               (root / "tools/naming/applied.txt").read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    rest = sorted({r["batch"] for r in rows} - set(applied))
    return applied + rest


def final_names(root: pathlib.Path):
    """Compose the renames of each entity across batches; yield (kind, old, new, owner)."""
    with (root / "tools/naming/renames.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["kind"] in KINDS and r["docs"] in ("code", "comments")]
    order = {b: i for i, b in enumerate(batch_order(root, rows))}
    rows.sort(key=lambda r: order[r["batch"]])

    entities: list[dict] = []
    latest: dict[tuple, dict] = {}
    types: dict[str, str] = {}
    for r in rows:
        kind = r["kind"]
        scope = r["scope"] if kind in SCOPED else ""
        key = (kind, leaf(r["old"]), scope)
        entity = latest.pop(key, None)
        if entity is None:
            entity = {"kind": kind, "old": r["old"], "scope": scope}
            entities.append(entity)
        entity["new"] = r["new"]
        latest[(kind, leaf(r["new"]), scope)] = entity
    for e in entities:
        if e["kind"] in ("type", "enum"):
            types[leaf(e["old"])] = e["new"]
    for e in entities:
        owner = ""
        if e["scope"]:
            _, _, name = e["scope"].partition(":")
            owner = types.get(name, name)
        if e["kind"] in SCOPED and "::" in e["new"]:
            # A member that moved to another type names its owner in the release.
            owner = e["new"].rpartition("::")[0]
        yield e["kind"], e["old"], e["new"], owner


def header_words(root: pathlib.Path) -> set[str]:
    """Every identifier spelled in a header under include/fall_n/."""
    words: set[str] = set()
    for f in (root / "include/fall_n").rglob("*.hh"):
        words.update(WORD.findall(f.read_text(encoding="utf-8", errors="replace")))
    return words


def cell(text: str) -> str:
    """A table cell with the name as code."""
    return "`" + text.replace("|", "\\|") + "`" if text else ""


def header_rows(root: pathlib.Path):
    """Yield (snapshot path, release path or note) for every header of destinations.csv."""
    with (root / "tools/naming/destinations.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            old = "src/" + r["current_file"]
            new = r["new_file"]
            target = root / "include/fall_n" / new
            if new not in ("", "-") and target.is_file():
                where = "<fall_n/" + new + ">"
                if "/detail/" in new:
                    yield old, cell(where) + " (internal)"
                elif r["status"] == "merge":
                    yield old, "merged into " + cell(where)
                else:
                    yield old, cell(where)
            else:
                yield old, "removed"


def render(root: pathlib.Path) -> str:
    words = header_words(root)
    seen = set()
    by_kind: dict[str, list[tuple[str, str, str]]] = {k: [] for k in KINDS}
    for kind, old, new, owner in final_names(root):
        if leaf(old) == leaf(new) and "::" not in new:
            continue
        if "::detail::" in new or leaf(new) not in words:
            continue
        if kind in SCOPED and owner and leaf(owner) not in words:
            continue
        row = (old, new, owner)
        if (kind, row) in seen:
            continue
        seen.add((kind, row))
        by_kind[kind].append(row)

    out = [
        "<!-- Generated by tools/name_map.py from tools/naming/renames.csv and",
        "     tools/naming/destinations.csv. Do not edit; run `py -3.12 tools/name_map.py`. -->",
        "",
        "# Name map",
        "",
        "Every public name of the research snapshot that the release renamed or moved, with its",
        "name in this release. The release keeps no alias for a snapshot name, so a program written",
        "against the snapshot is ported with this map ({doc}`../guides/migrate`). Names of the",
        "snapshot that the release removed are not listed; `CHANGELOG.md` lists the removals.",
        "",
        "The page is generated by `tools/name_map.py` from the renaming table",
        "`tools/naming/renames.csv` and the header map `tools/naming/destinations.csv`, and CI",
        "checks that it is up to date.",
        "",
        "## Headers",
        "",
        "Paths of the snapshot under `src/` and the header of the release that holds their",
        "declarations. An internal header lives in a `detail` directory and is not public.",
        "",
        "| Snapshot header | Release header |",
        "|---|---|",
    ]
    for old, new in sorted(header_rows(root)):
        out.append(f"| {cell(old)} | {new} |")
    for kind, title in KINDS.items():
        rows = sorted(by_kind[kind], key=lambda r: (r[0].lower(), r[2], r[1]))
        if not rows:
            continue
        out += ["", f"## {title}", ""]
        if kind in SCOPED:
            out += ["| Snapshot name | Release name | Owner in the release |", "|---|---|---|"]
            out += [f"| {cell(o)} | {cell(leaf(n))} | {cell(w)} |" for o, n, w in rows]
        else:
            out += ["| Snapshot name | Release name |", "|---|---|"]
            out += [f"| {cell(o)} | {cell(n)} |" for o, n, _ in rows]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    page = render(root)
    path = root / PAGE
    if args.check:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != page:
            print(f"{PAGE} is out of date; run py -3.12 tools/name_map.py")
            return 1
        print(f"{PAGE} is up to date")
        return 0
    path.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
