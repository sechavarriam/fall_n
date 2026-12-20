#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Move the headers of a batch to include/fall_n/ and rewrite every include (plan section J3).

The third commit of each rename batch moves the files of its namespaces to their final path.
tools/naming/destinations.csv gives, for each header under src/, its new path under
include/fall_n/, its namespace and a status:
  public, detail   the file moves (git mv);
  merge            several files share one new path: their contents are joined into it, in
                   include order, and the sources are removed;
  delete, leaves, open
                   the file stays where it is (deleted by an interface change, leaving with
                   the campaign code, or not decided yet).
A new path with braces (kin/beam/{Formulation,Corotational}.hh) is a split: the tool leaves
the file in place and reports it, and the split is a hand-written commit of the batch.

For the selected namespaces the tool
  1. moves every public or detail header and joins every merge group whose sources all
     belong to the selection (a group that targets a file moved by an earlier batch is
     appended to it);
  2. rewrites the include lines of every C++ file of the tree. Each include is resolved
     against the old layout (the directory of the including file, then the project root,
     then tests/support); a target that moved is written <fall_n/...>; a target that did not
     move, included from a file that moved, is written "src/..." from the project root (the
     temporary second include root); every other line is left as it is;
  3. replaces the include guard of every moved or joined header by #pragma once;
  4. drops includes that became duplicates or that point into the same joined file.

Usage
  py -3.12 tools/naming/move.py --namespaces util petsc optim [--write] [--root .]
Without --write the tool reports what it would change and writes nothing.
"""
import argparse
import collections
import csv
import pathlib
import posixpath
import re
import subprocess
import sys

MOVING = {"public", "detail", "merge"}
INCLUDE = re.compile(r'^(\s*#\s*include\s*)([<"])([^>"]+)([>"])(.*)$')
SOURCES = (".hh", ".h", ".hpp", ".cpp", ".cc", ".cxx", ".inl", ".ipp", ".tpp")
SEARCH = ("", "tests/support")      # roots tried after the including file's directory


def git(root, *args, check=True):
    return subprocess.run(["git", "-C", str(root), *args], check=check, capture_output=True,
                          text=True, encoding="utf-8").stdout


def tracked_sources(root):
    return [p for p in git(root, "ls-files").splitlines() if p.endswith(SOURCES)]


def read_destinations(root):
    with open(root / "tools/naming/destinations.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve(includer, target, files):
    """The repository path an include names, against the old layout, or None."""
    base = posixpath.dirname(includer)
    for root in (base, *SEARCH):
        path = posixpath.normpath(posixpath.join(root, target))
        if path in files:
            return path
    return None


def strip_guard(text):
    """Replaces a classic include guard by #pragma once; returns (text, changed)."""
    lines = text.split("\n")
    # Mask block comments (keeping line breaks) so that only code lines count.
    masked = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text,
                    flags=re.S).split("\n")
    code = [i for i, l in enumerate(masked) if l.strip() and not l.strip().startswith("//")]
    if len(code) < 3:
        return text, False
    i, j = code[0], code[1]
    m1 = re.match(r"\s*#\s*ifndef\s+(\w+)\s*$", lines[i])
    m2 = re.match(r"\s*#\s*define\s+(\w+)\s*$", lines[j])
    k = code[-1]
    m3 = re.match(r"\s*#\s*endif\b", lines[k])
    if not (m1 and m2 and m3 and m1.group(1) == m2.group(1)):
        return text, False
    lines[i] = "#pragma once"
    del lines[k]
    del lines[j]
    out = "\n".join(lines)
    return re.sub(r"\n{3,}\Z", "\n", out.rstrip("\n") + "\n"), True


def plan_moves(rows, namespaces, files, root):
    """Returns (moves: old -> new, groups: new -> [old ...] for joined files, notes)."""
    by_new = collections.defaultdict(list)
    notes = []
    for r in rows:
        if r["status"] not in MOVING or r["namespace"] not in namespaces:
            continue
        if r["new_file"] in ("", "-"):
            raise SystemExit(f"destinations.csv: {r['current_file']} has status "
                             f"{r['status']} but no new path")
        if "{" in r["new_file"]:
            notes.append(f"split by hand (not moved): src/{r['current_file']} -> {r['new_file']}")
            continue
        old = "src/" + r["current_file"]
        if old not in files:
            notes.append(f"missing (already gone?): {old}")
            continue
        by_new["include/fall_n/" + r["new_file"]].append(old)
    moves, groups = {}, {}
    for new, olds in by_new.items():
        for old in olds:
            moves[old] = new
        if len(olds) > 1 or (root / new).exists():
            groups[new] = olds
    return moves, groups, notes


def include_order(olds, texts, files):
    """Sources of a joined file in dependency order (an included source comes first)."""
    deps = {o: set() for o in olds}
    for o in olds:
        for line in texts[o].split("\n"):
            m = INCLUDE.match(line)
            if m:
                t = resolve(o, m.group(3), files)
                if t in deps and t != o:
                    deps[o].add(t)
    order, seen = [], set()

    def visit(o, stack):
        if o in seen:
            return
        if o in stack:
            raise SystemExit(f"include cycle inside a joined file: {' -> '.join(stack + [o])}")
        for d in sorted(deps[o]):
            visit(d, stack + [o])
        seen.add(o)
        order.append(o)

    for o in sorted(olds):
        visit(o, [])
    return order


def rewrite_includes(path_old, path_new, text, moves, files, group_of):
    """Rewrites the include lines of one file; returns (text, number of changed lines)."""
    out, changed, seen = [], 0, set()
    for line in text.split("\n"):
        m = INCLUDE.match(line)
        if not m:
            out.append(line)
            continue
        target_old = resolve(path_old, m.group(3), files)
        if target_old is None:
            out.append(line)
            continue
        target_new = moves.get(target_old, target_old)
        if group_of.get(target_new) is not None and target_new == path_new:
            changed += 1          # include of a chunk of the same joined file
            continue
        if target_new.startswith("include/"):
            spelled = f"#include <{target_new[len('include/'):]}>"
        elif path_new != path_old or target_new != target_old:
            spelled = f'#include "{target_new}"'
        else:
            spelled = None
        if target_new in seen:
            changed += 1          # duplicate after the move
            continue
        seen.add(target_new)
        if spelled is None:
            out.append(line)
        else:
            new_line = spelled + m.group(5)
            changed += new_line != line
            out.append(new_line)
    return "\n".join(out), changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--namespaces", nargs="+", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    root = pathlib.Path(args.root)

    files = set(tracked_sources(root))
    rows = read_destinations(root)
    moves, groups, notes = plan_moves(rows, set(args.namespaces), files, root)
    if not moves:
        print("nothing to move")
        return 0
    texts = {p: (root / p).read_text(encoding="utf-8") for p in files}
    group_of = {new: new for new in groups}

    # New content of every file of the tree, keyed by its new path.
    new_texts, include_changes, guards = {}, 0, []
    for path_old in sorted(files):
        path_new = moves.get(path_old, path_old)
        if path_new in groups:
            continue                   # joined below
        text, n = rewrite_includes(path_old, path_new, texts[path_old], moves, files, group_of)
        include_changes += n
        if path_new != path_old:
            text, ok = strip_guard(text)
            guards.append((path_new, ok or "#pragma once" in text))
        if text != texts[path_old] or path_new != path_old:
            new_texts[path_new] = (path_old, text)

    joined = {}
    for new, olds in groups.items():
        chunks = []
        if new in texts and new not in olds:       # target moved by an earlier batch
            text, n = rewrite_includes(new, new, texts[new], moves, files, group_of)
            include_changes += n
            chunks.append(text)
        for old in include_order(olds, texts, files):
            text, n = rewrite_includes(old, new, texts[old], moves, files, group_of)
            include_changes += n
            chunks.append(strip_guard(text)[0])
        lines, seen = ["#pragma once", ""], set()
        for chunk in chunks:
            for line in chunk.rstrip("\n").split("\n"):
                m = INCLUDE.match(line)
                if line.strip() == "#pragma once":
                    continue
                if m:
                    key = m.group(3)
                    if key in seen:
                        continue
                    seen.add(key)
                lines.append(line)
            lines.append("")
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip("\n") + "\n"
        joined[new] = (olds, body)

    print(f"move: {sum(1 for o, n in moves.items() if n not in groups)} files, "
          f"join: {len(joined)} files from {sum(len(v[0]) for v in joined.values())} sources, "
          f"include lines changed: {include_changes}")
    for path, ok in guards:
        if not ok:
            print(f"  no classic guard (left as is): {path}")
    for n in notes:
        print(f"  {n}")
    if not args.write:
        for old, new in sorted(moves.items()):
            print(f"  {old} -> {new}{'  (joined)' if new in groups else ''}")
        return 0

    for old, new in sorted(moves.items()):
        if new in groups:
            continue
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        git(root, "mv", old, new)
    for path_new, (path_old, text) in new_texts.items():
        (root / path_new).write_text(text, encoding="utf-8", newline="\n")
    for new, (olds, body) in joined.items():
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        (root / new).write_text(body, encoding="utf-8", newline="\n")
        git(root, "rm", "-q", *olds)
        git(root, "add", new)
    git(root, "add", "-A", "--", *sorted({p for p in new_texts}))
    print("written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
