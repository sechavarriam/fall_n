#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that a wrap batch leaves every declaration of its files in the new namespace.

A wrap batch (B1w, B2w, ...) moves only the declarations that have a row. A declaration
without a row stays in its old namespace, the next commit of the batch moves its file to
include/fall_n/<ns>/, and the error only shows when somebody looks for it there. This tool
runs the wrap of a batch in memory (nothing is written) over the headers whose destination
namespace is selected, parses the result and reports

  - every namespace-scope declaration that is not in fall_n::<ns> or below it. A name that
    some row of the table sends to the root namespace (fall_n::Model, fall_n::Domain, ...)
    may stay in fall_n itself;
  - every header under src/ (outside src/validation) that has no row in destinations.csv;
  - every wrap error, as wrap.py would print it.

Out-of-line member definitions (Foo::bar) follow their class and are not reported. The
overloads of customization points (labels(E), to_string(E)) go where wrap.py sends them,
with the namespace of the type they take.
Headers whose status is delete, leaves or open are skipped. Two cases are listed apart and
do not fail the check: a declaration that a row moves into a class (a manual move of the
interface step), and a declaration that a row sends to the namespace of another directory
(misfiled: its header moves with the batch, the declaration should move to a header of its
own namespace later).

Usage
  py -3.12 tools/naming/coverage.py --batch B1w --namespaces util petsc optim [--root .]
  py -3.12 tools/naming/coverage.py --batch B6aw B6bw --namespaces mat
Exit code 0 when nothing is reported.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from apply import load_rows, source_files       # noqa: E402
from wrap import TypeIndex, customization_rows, parse, wrap_text  # noqa: E402

MOVING = {"public", "detail", "merge"}
SKIPPED_KINDS = {"namespace", "using-directive", "static_assert", "asm", "empty", ""}


def destination_rows(root):
    with open(root / "tools/naming/destinations.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def root_names(table):
    """Leaves that some row sends to fall_n itself."""
    names = set()
    with open(table, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            new = (r.get("new") or "").strip()
            if new.startswith("fall_n::") and new.count("::") == 1:
                names.add(new.split("::", 1)[1])
    return names


def placed(path, name, ns, roots):
    home = "fall_n::" + ns
    if path == home or path.startswith(home + "::"):
        return True
    return path == "fall_n" and name in roots


def declarations(text):
    """(namespace path, kind, name) of every namespace-scope declaration of a file."""
    _, _, blocks = parse(text)
    out = []
    for b in blocks:
        for s in b.stmts:
            for kind, name, quals in s.declares:
                if kind in SKIPPED_KINDS or quals or not name:
                    continue
                out.append((b.path, kind, name))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--batch", nargs="+", required=True,
                    help="wrap batches, for example B1w (several for one namespace: B6aw B6bw)")
    ap.add_argument("--namespaces", nargs="+", required=True)
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    table = pathlib.Path(args.table)
    table = table if table.is_absolute() else root / table
    rows = customization_rows([r for b in args.batch for r in load_rows(table, b)])
    roots = root_names(table)
    dest = destination_rows(root)
    known = {"src/" + r["current_file"] for r in dest}

    headers = sorted(p.relative_to(root).as_posix() for p in (root / "src").rglob("*")
                     if p.suffix in (".hh", ".h", ".hpp")
                     and not p.relative_to(root).as_posix().startswith("src/validation/"))
    unlisted = [h for h in headers if h not in known]

    selected = [(("src/" + r["current_file"]), r["namespace"]) for r in dest
                if r["status"] in MOVING and r["namespace"] in args.namespaces]
    manual = {r.old for r in rows if r.new_ns.rsplit("::", 1)[-1][:1].isupper()}
    explicit = {(r.new_ns, r.old) for r in rows}
    types = TypeIndex({f.relative_to(root).as_posix(): f.read_text(encoding="utf-8",
                                                                   errors="replace")
                       for f in source_files(root) if f.suffix in (".hh", ".h", ".hpp")})
    errors, left, by_hand, misfiled = [], [], [], []
    for rel, ns in selected:
        f = root / rel
        if not f.exists():
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        new_text, _, errs = wrap_text(text, rel, rows, types=types)
        errors += errs
        for path, kind, name in declarations(new_text):
            if placed(path, name, ns, roots):
                continue
            entry = (rel, ns, path or "(global)", kind, name)
            if name in manual:
                by_hand.append(entry)
            elif (path, name) in explicit:
                misfiled.append(entry)
            else:
                left.append(entry)

    print(f"coverage {' '.join(args.batch)} ({' '.join(args.namespaces)}): headers {len(selected)}  "
          f"rows {len(rows)}  declarations left behind {len(left)}  "
          f"wrap errors {len(errors)}  headers without destination {len(unlisted)}  "
          f"moved by hand {len(by_hand)}  misfiled {len(misfiled)}")
    for rel, ns, path, kind, name in left:
        print(f"  left     {rel}: {kind} {name} stays in {path}, expected fall_n::{ns}")
    for e in errors:
        print(f"  error    {e}")
    for h in unlisted:
        print(f"  no row   {h}")
    for rel, ns, path, kind, name in by_hand:
        print(f"  by hand  {rel}: {kind} {name} moves into a class (interface step)")
    for rel, ns, path, kind, name in misfiled:
        print(f"  misfiled {rel}: {kind} {name} goes to {path}, its header to fall_n::{ns}")
    return 1 if (left or errors or unlisted) else 0


if __name__ == "__main__":
    sys.exit(main())
