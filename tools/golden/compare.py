# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Compare two golden output trees.

Usage: py -3.12 tools/golden/compare.py <baseline-dir> <candidate-dir> [--masks tools/golden/volatile.json]

A golden tree holds what one run of the golden set wrote: test logs, CSV, JSON, VTU and
plain text. Two trees match when every file exists in both and every value is identical
after the declared volatile fields are masked. Masks are listed by explicit name in
volatile.json, each with its reason; nothing is masked by a loose pattern such as "time",
because dynamic analyses write physical time.

Each file that differs gives its first difference and how many lines, cells, entries or
values differ in it. The two deviations cover CSV, JSON and VTK values, not numbers inside
text.

Exit status: 0 when the trees match, 1 when they differ, 2 on usage errors.
"""
from __future__ import annotations

import argparse
import base64
import csv
import difflib
import io
import json
import math
import pathlib
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zlib

sys.stdout.reconfigure(encoding="utf-8")


class Report:
    def __init__(self) -> None:
        self.files_compared = 0
        self.differences: list[str] = []
        self.max_abs = 0.0
        self.max_rel = 0.0

    def numeric(self, a: float, b: float) -> None:
        if math.isnan(a) and math.isnan(b):
            return
        d = abs(a - b)
        self.max_abs = max(self.max_abs, d)
        scale = max(abs(a), abs(b))
        if scale > 0.0:
            self.max_rel = max(self.max_rel, d / scale)

    def differ(self, where: str, what: str) -> None:
        self.differences.append(f"{where}: {what}")


def as_float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def mask_text(text: str, patterns: list[re.Pattern[str]]) -> str:
    """Replace each match by <masked>. A pattern with a group named `keep` keeps that
    group and masks only the rest of the match (for table rows whose last columns are
    wall-clock times)."""
    for p in patterns:
        if "keep" in p.groupindex:
            text = p.sub(lambda m: m.group("keep") + " <masked>", text)
        else:
            text = p.sub("<masked>", text)
    return text


def count_changed(la: list[str], lb: list[str]) -> int:
    """Number of lines that differ. A replaced line counts once, and so does each line that
    only one side has."""
    if len(la) == len(lb):
        return sum(x != y for x, y in zip(la, lb))
    blocks = difflib.SequenceMatcher(None, la, lb).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in blocks if tag != "equal")


def compare_lines(rel: str, a: str, b: str, patterns, rep: Report) -> None:
    la = mask_text(a, patterns).splitlines()
    lb = mask_text(b, patterns).splitlines()
    if la == lb:
        return
    total = f"({count_changed(la, lb)} lines differ)"
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x != y:
            rep.differ(f"{rel}:{i}", f"{x[:120]!r} != {y[:120]!r} {total}")
            return
    rep.differ(rel, f"line count {len(la)} != {len(lb)} {total}")


def compare_csv(rel: str, a: str, b: str, masks: dict, rep: Report) -> None:
    ra = list(csv.reader(io.StringIO(a)))
    rb = list(csv.reader(io.StringIO(b)))
    if not ra or not rb:
        if ra != rb:
            rep.differ(rel, "one file is empty")
        return
    if ra[0] != rb[0]:
        rep.differ(rel, f"header {ra[0][:6]} != {rb[0][:6]}")
        return
    skip = {i for i, h in enumerate(ra[0]) if h.strip() in masks.get("csv_columns", {})}
    if len(ra) != len(rb):
        rep.differ(rel, f"row count {len(ra)} != {len(rb)}")
    first = None
    changed = 0
    for r, (x, y) in enumerate(zip(ra[1:], rb[1:]), 2):
        for c, (u, v) in enumerate(zip(x, y)):
            if c in skip or u == v:
                continue
            changed += 1
            fu, fv = as_float(u), as_float(v)
            if fu is not None and fv is not None:
                rep.numeric(fu, fv)
            if first is None:
                first = f"row {r}, column {ra[0][c] if c < len(ra[0]) else c}: {u} != {v}"
        if len(x) != len(y) and first is None:
            first = f"row {r}: {len(x)} cells != {len(y)}"
    if first:
        rep.differ(rel, f"{first} ({changed} cells differ)")


def walk_json(path: str, x, y, keys: set[str], rep: Report, out: list[str]) -> None:
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k in keys:
                continue
            if k not in x or k not in y:
                out.append(f"{path}/{k} missing on one side")
                continue
            walk_json(f"{path}/{k}", x[k], y[k], keys, rep, out)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(f"{path} length {len(x)} != {len(y)}")
        for i, (u, v) in enumerate(zip(x, y)):
            walk_json(f"{path}[{i}]", u, v, keys, rep, out)
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if x != y:
            rep.numeric(float(x), float(y))
            out.append(f"{path}: {x!r} != {y!r}")
    elif x != y:
        out.append(f"{path}: {str(x)[:80]!r} != {str(y)[:80]!r}")


def compare_json(rel: str, a: str, b: str, masks: dict, rep: Report) -> None:
    try:
        ja, jb = json.loads(a), json.loads(b)
    except json.JSONDecodeError:
        compare_lines(rel, a, b, masks["_text"], rep)
        return
    out: list[str] = []
    walk_json("", ja, jb, set(masks.get("json_keys", {})), rep, out)
    if out:
        rep.differ(rel, out[0] + (f" (+{len(out) - 1} more)" if len(out) > 1 else ""))


VTK_TYPES = {"Float64": "d", "Float32": "f", "Int64": "q", "Int32": "i", "Int16": "h",
             "Int8": "b", "UInt64": "Q", "UInt32": "I", "UInt16": "H", "UInt8": "B"}


def decode_array(el: ET.Element, header: str, compressed: bool) -> list[float] | str:
    fmt = el.get("format", "ascii")
    kind = VTK_TYPES.get(el.get("type", ""))
    text = (el.text or "").strip()
    if fmt == "ascii" or kind is None:
        return text
    raw = base64.b64decode(text)
    hsize = 8 if header == "UInt64" else 4
    hfmt = "<Q" if hsize == 8 else "<I"
    if not compressed:
        (n,) = struct.unpack(hfmt, raw[:hsize])
        payload = raw[hsize:hsize + n]
    else:
        nblocks, _bs, _last = struct.unpack("<" + hfmt[1] * 3, raw[:3 * hsize])
        sizes = struct.unpack("<" + hfmt[1] * nblocks, raw[3 * hsize:(3 + nblocks) * hsize])
        # the compressed blocks follow the header in a second base64 stream in some
        # writers; decode it whole when the header consumed the first stream
        body = raw[(3 + nblocks) * hsize:]
        payload = b"".join(zlib.decompress(body[sum(sizes[:i]):sum(sizes[:i + 1])])
                           for i in range(nblocks))
    width = struct.calcsize(kind)
    return list(struct.unpack("<" + kind * (len(payload) // width), payload))


def compare_vtk(rel: str, a: bytes, b: bytes, masks: dict, rep: Report) -> None:
    try:
        ta, tb = ET.fromstring(a), ET.fromstring(b)
    except ET.ParseError:
        if a != b:
            rep.differ(rel, "binary or appended VTK file differs byte-wise")
        return
    header = ta.get("header_type", "UInt32")
    compressed = ta.get("compressor") is not None
    da, db = list(ta.iter("DataArray")), list(tb.iter("DataArray"))
    if [d.get("Name") for d in da] != [d.get("Name") for d in db]:
        rep.differ(rel, "different DataArray names")
        return
    for x, y in zip(da, db):
        name = x.get("Name") or "?"
        if name in masks.get("vtk_arrays", {}):
            continue
        u, v = decode_array(x, header, compressed), decode_array(y, header, compressed)
        if isinstance(u, str) or isinstance(v, str):
            u = [as_float(t) for t in str(u).split()]
            v = [as_float(t) for t in str(v).split()]
        if len(u) != len(v):
            rep.differ(rel, f"DataArray {name}: {len(u)} values != {len(v)}")
            continue
        bad = [(i, p, q) for i, (p, q) in enumerate(zip(u, v)) if p != q]
        for _, p, q in bad:
            if p is not None and q is not None:
                rep.numeric(float(p), float(q))
        if bad:
            i, p, q = bad[0]
            rep.differ(rel, f"DataArray {name}[{i}]: {p!r} != {q!r} ({len(bad)} values differ)")
    for tag in ("Piece", "DataSet"):
        pa = [dict(e.attrib) for e in ta.iter(tag)]
        pb = [dict(e.attrib) for e in tb.iter(tag)]
        for d in pa + pb:
            d.pop("file", None)
        if pa != pb:
            rep.differ(rel, f"{tag} attributes differ")


def root_forms(root: pathlib.Path) -> list[str]:
    """Spellings of a tree's own root path that a program may print (both separators,
    JSON-escaped backslashes), longest first."""
    r = str(root.resolve())
    forms = {r, r.replace("\\", "/"), r.replace("\\", "\\\\"), r.replace("/", "\\")}
    return sorted(forms, key=len, reverse=True)


def normalize_root(data: bytes, forms: list[str]) -> bytes:
    for f in forms:
        data = data.replace(f.encode("utf-8"), b"<ROOT>")
        data = data.replace(f.lower().encode("utf-8"), b"<ROOT>")
    return data


def compare_trees(base: pathlib.Path, cand: pathlib.Path, masks: dict,
                  equate: list[tuple[str, str]] = ()) -> Report:
    """Compare every file of two trees. Each tree's own root path, wherever a program
    printed it, is replaced by <ROOT> before comparing."""
    rep = Report()
    forms_a, forms_b = root_forms(base), root_forms(cand)
    # paths given with --equate (source and build trees of each recording) count as equal
    for pa, pb in equate:
        forms_a += root_forms(pathlib.Path(pa))
        forms_b += root_forms(pathlib.Path(pb))
    forms_a.sort(key=len, reverse=True)
    forms_b.sort(key=len, reverse=True)
    fa = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
    fb = {p.relative_to(cand).as_posix() for p in cand.rglob("*") if p.is_file()}
    ignored = [re.compile(x) for x in masks.get("ignored_files", {})]
    fa = {f for f in fa if not any(r.search(f) for r in ignored)}
    fb = {f for f in fb if not any(r.search(f) for r in ignored)}
    for f in sorted(fa - fb):
        rep.differ(f, "missing in candidate")
    for f in sorted(fb - fa):
        rep.differ(f, "only in candidate")
    for rel in sorted(fa & fb):
        rep.files_compared += 1
        a, b = (base / rel).read_bytes(), (cand / rel).read_bytes()
        if a == b:
            continue
        a, b = normalize_root(a, forms_a), normalize_root(b, forms_b)
        if a == b:
            continue
        ext = pathlib.PurePosixPath(rel).suffix.lower()
        if ext in (".vtu", ".vtp", ".vts", ".vtm", ".pvd", ".vtr"):
            compare_vtk(rel, a, b, masks, rep)
            continue
        ta, tb = a.decode("utf-8", "replace"), b.decode("utf-8", "replace")
        if ext == ".csv":
            compare_csv(rel, ta, tb, masks, rep)
        elif ext == ".json":
            compare_json(rel, ta, tb, masks, rep)
        else:
            compare_lines(rel, ta, tb, masks["_text"], rep)
    return rep


def load_masks(path: pathlib.Path) -> dict:
    masks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    masks["_text"] = [re.compile(p) for p in masks.get("text_patterns", {})]
    return masks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("baseline", type=pathlib.Path)
    ap.add_argument("candidate", type=pathlib.Path)
    ap.add_argument("--equate", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="path A in the baseline and path B in the candidate are the same "
                         "place (for example the source trees of the two builds)")
    ap.add_argument("--masks", type=pathlib.Path,
                    default=pathlib.Path(__file__).with_name("volatile.json"))
    args = ap.parse_args()
    if not args.baseline.is_dir() or not args.candidate.is_dir():
        print("both arguments must be directories")
        return 2
    rep = compare_trees(args.baseline, args.candidate, load_masks(args.masks), args.equate)
    print(f"files compared: {rep.files_compared}")
    print(f"max abs deviation: {rep.max_abs:.3e}, max rel deviation: {rep.max_rel:.3e}")
    if not rep.differences:
        print("IDENTICAL after masks")
        return 0
    print(f"{len(rep.differences)} differences, first ones:")
    for d in rep.differences[:20]:
        print("  " + d)
    return 1


if __name__ == "__main__":
    sys.exit(main())
