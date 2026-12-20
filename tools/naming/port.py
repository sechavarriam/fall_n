#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Port a change from the unfiltered archive into this repository (plan section I2).

For each file a commit of the archive touches, the tool reads the file before and after
the commit with `git show` (read only), applies the renames of every batch already
applied here (tools/naming/applied.txt), maps the path through
tools/naming/destinations.csv once the file has moved, rewrites #include operands the same
way, and writes one unified diff. Apply it with `git apply -3 --index <patch>`.

Usage
  py -3.12 tools/naming/port.py --archive C:/MyLibs/fall_n --commit <sha> [--out x.patch]
  py -3.12 tools/naming/port.py --archive C:/MyLibs/fall_n --range A..B [--out x.patch]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import apply  # noqa: E402

INCLUDE = re.compile(r'^(\s*#\s*include\s+")([^"]+)(")', re.M)


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p


def show(repo, rev, path):
    p = git(repo, "show", f"{rev}:{path}", check=False)
    return p.stdout if p.returncode == 0 else None


def load_destinations(root):
    table = root / "tools" / "naming" / "destinations.csv"
    out = {}
    if table.exists():
        for r in csv.DictReader(open(table, encoding="utf-8")):
            out["src/" + r["current_file"]] = r["new_file"]
    return out


def target_path(root, path, dest):
    """Where `path` of the archive lives here."""
    if (root / path).exists():
        return path
    new = dest.get(path)
    if new and new not in ("-", "") and (root / "include" / "fall_n" / new).exists():
        return "include/fall_n/" + new
    return path


def rewrite_includes(text, src_path, root, dest):
    """Point #include operands at moved headers."""
    base = pathlib.PurePosixPath(src_path).parent

    def fix(m):
        inc = m.group(2)
        for cand in (str((base / inc)), inc, "src/" + inc):
            norm = str(pathlib.PurePosixPath(cand))
            parts = []
            for piece in norm.split("/"):
                if piece == "..":
                    if parts:
                        parts.pop()
                elif piece != ".":
                    parts.append(piece)
            key = "/".join(parts)
            if key in dest:
                tgt = target_path(root, key, dest)
                if tgt.startswith("include/fall_n/"):
                    return m.group(1) + "fall_n/" + tgt[len("include/fall_n/"):] + m.group(3)
                return m.group(0)
        return m.group(0)

    return INCLUDE.sub(fix, text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    ap.add_argument("--archive", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--commit")
    g.add_argument("--range")
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    archive = pathlib.Path(args.archive)

    applied_file = root / "tools" / "naming" / "applied.txt"
    batches = [line.strip() for line in applied_file.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith("#")] if applied_file.exists() else []
    # One pass per batch, in the order they were applied, as on main: a wrap batch
    # qualifies a name and the batch after it renames the qualified name.
    table = root / args.table
    passes = [apply.load_rows(table, b) for b in batches] if table.exists() else []
    passes = [p for p in passes if p]
    rows = [r for p in passes for r in p]
    dest = load_destinations(root)

    if args.commit:
        base, head = f"{args.commit}^", args.commit
    else:
        base, head = args.range.split("..")
    owners = None
    if rows:   # member owners of the archive tree, which still uses the old names
        names = git(archive, "ls-tree", "-r", "--name-only", base).stdout.split("\n")
        owners = apply.member_owners(
            show(archive, base, n) for n in names if n.endswith((".hh", ".cpp", ".h", ".hpp")))
    changes = git(archive, "diff", "--name-status", "--no-renames", base, head).stdout
    patch, notes = [], []
    for line in changes.splitlines():
        status, path = line.split("\t", 1)
        before = show(archive, base, path) if status != "A" else None
        after = show(archive, head, path) if status != "D" else None
        tgt = target_path(root, path, dest)
        texts = []
        for text in (before, after):
            if text is None:
                texts.append(None)
                continue
            if path.endswith((".hh", ".cpp", ".h", ".hpp")):
                for batch_rows in passes:
                    text, _, amb, errs = apply.rename_text(text, tgt, batch_rows, owners=owners)
                    notes += [f"ambiguous {a[0]}:{a[1]} {a[2]}" for a in amb] + errs
            if path.endswith((".hh", ".cpp", ".h", ".hpp")):
                text = rewrite_includes(text, path, root, dest)
            texts.append(text)
        a_lines = texts[0].splitlines(keepends=True) if texts[0] is not None else []
        b_lines = texts[1].splitlines(keepends=True) if texts[1] is not None else []
        a_name = f"a/{tgt}" if texts[0] is not None else "/dev/null"
        b_name = f"b/{tgt}" if texts[1] is not None else "/dev/null"
        diff = list(difflib.unified_diff(a_lines, b_lines, a_name, b_name, n=3))
        if not diff:
            continue
        header = [f"diff --git a/{tgt} b/{tgt}\n"]
        if texts[0] is None:
            header.append("new file mode 100644\n")
        elif texts[1] is None:
            header.append("deleted file mode 100644\n")
        patch += header + [d if d.endswith("\n") else d + "\n\\ No newline at end of file\n"
                           for d in diff]
        if tgt != path:
            notes.append(f"path {path} -> {tgt}")

    out = "".join(patch)
    if args.out:
        pathlib.Path(args.out).write_text(out, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}: {sum(1 for l in patch if l.startswith('diff --git'))} files, "
              f"batches applied {batches or 'none'}")
    else:
        sys.stdout.write(out)
    for n in notes:
        print("  " + n, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
