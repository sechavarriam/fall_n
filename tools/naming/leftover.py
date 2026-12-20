# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Leftovers of applied rename batches that the compiler cannot see.

The rename loop fixes what fails to compile. Code that no translation unit instantiates (a
branch of an `if constexpr` taken by no test, a member template no one calls) keeps an old
name without any error, and a row whose class or namespace the tree no longer spells applies
to nothing without failing. After a batch this tool reports, for the member rows of the
batches given:

  declared  a class of the row still declares the old member name
  dangling  `.old` or `->old` where no class of the tree declares `old` (data members and
            member functions; enumerators and `T::old` are left to the compiler)

and, for the namespace rows, `declared` when a declaration of the old leaf still sits in the
row's new namespace. Each report is either a missed site (fix it with a row or a position)
or an explained exception; the lot is not verified until the list is empty or explained.

  py -3.12 tools/naming/leftover.py --root . --batch B2 --batch B2c [--paths src tests ...]
"""
import argparse
import collections
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import apply  # noqa: E402

ACCESS = re.compile(r"(?:\.|->)\s*(?:template\s+)?([A-Za-z_]\w*)")


def class_names(rows_all):
    """Old class name -> every name it has had (old and new leaves of type rows)."""
    names = collections.defaultdict(set)
    for r in rows_all:
        if r.kind in ("type", "alias"):
            names[r.old] |= {r.old, r.new_leaf}
    return names


def code_only(text):
    """The text with comments, strings and characters blanked (offsets kept)."""
    out = []
    for t in apply.tokenize(text):
        if t.kind in ("lc", "bc", "str", "chr", "raw"):
            out.append(re.sub(r"[^\n]", " ", t.text))
        else:
            out.append(t.text)
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--batch", action="append", required=True)
    ap.add_argument("--table", default="tools/naming/renames.csv")
    ap.add_argument("--paths", nargs="*", default=None)
    a = ap.parse_args(argv)
    root = pathlib.Path(a.root)
    table = root / a.table
    rows = [r for b in a.batch for r in apply.load_rows(table, b)]
    every = apply.load_rows(table, None)
    files = apply.source_files(root, a.paths)
    texts = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    owners = apply.member_owners(texts.values())
    aliases = class_names(every)
    reports = []

    for r in rows:
        if r.kind not in apply.MEMBER_KINDS or not r.scope.startswith("class:"):
            continue
        cls = r.scope.split(":", 1)[1].split("::")[-1]
        names = aliases.get(cls, {cls}) | {cls}
        if r.old != r.new_leaf and owners.get(r.old, set()) & names:
            reports.append(("declared", r.id, f"{sorted(owners[r.old] & names)} still declares "
                                              f"'{r.old}' (row says '{r.new_leaf}')"))

    gone = {r.old for r in rows if r.kind == "member" and r.old != r.new_leaf
            and not owners.get(r.old) and r.old not in apply.EXTERNAL_MEMBERS}
    if gone:
        for f, text in texts.items():
            code = code_only(text)
            for m in ACCESS.finditer(code):
                if m.group(1) in gone:
                    line = code.count("\n", 0, m.start()) + 1
                    rel = f.relative_to(root).as_posix()
                    reports.append(("dangling", rel, f"line {line}: '{m.group(0).strip()}' "
                                                     f"names a member no class declares"))

    decls = apply.declared_names(files)
    for r in rows:
        if r.kind not in apply.NAMESPACE_KINDS or r.old == r.new_leaf or r.kind == "namespace":
            continue
        hits = [s for k, s in decls.get(r.old, ()) if s == r.new_ns]
        if hits:
            reports.append(("declared", r.id, f"'{r.old}' is still declared in {r.new_ns} "
                                              f"(row says '{r.new_leaf}')"))

    for kind, where, what in reports:
        print(f"{kind:9s} {where}: {what}")
    print(f"leftovers: {len(reports)}")
    return 1 if reports else 0


if __name__ == "__main__":
    sys.exit(main())
