#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Check that the version, the authors and the license agree across the metadata files.

CITATION.cff is the source. The other files must agree with it or with CMakeLists.txt:

  version  project(fall_n VERSION x.y.z) in CMakeLists.txt; `version` of CITATION.cff,
           codemeta.json and .zenodo.json; `release` (x.y.z) and `version` (x.y) of
           docs/conf.py; the version header, either cmake/version.hh.in (which must take
           the three numbers from project()) or a generated fall_n/version.hh given with
           --header.
  authors  the authors of CITATION.cff, in order, in codemeta.json (with the same ORCID
           where both give one) and in .zenodo.json; the `author` of docs/conf.py is the
           first author. Names compare without regard to case or to hyphens between
           family names.
  license  `license` of CITATION.cff, codemeta.json and .zenodo.json, the text of LICENSE,
           and the SPDX-License-Identifier of CMakeLists.txt, docs/conf.py and
           cmake/version.hh.in.

Until the release is tagged the metadata files may carry the version with a release
candidate suffix, -rc or -rc.N with N = 1, 2, ... (0.1.0-rc.1 for the first candidate of
0.1.0), the same in the three. --release, for the tagged commit, requires the plain version.

Exit code 0 when everything agrees, 1 otherwise.

Usage
  py -3.12 tools/check_metadata.py [--root DIR] [--header build/include/fall_n/version.hh]
                                   [--release]
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys

# The suffix of a release candidate: -rc, or -rc.N with N a positive integer.
PRERELEASE = re.compile(r"-rc(?:\.[1-9][0-9]*)?")
LICENSE_TITLES = {"MPL-2.0": "Mozilla Public License Version 2.0"}


def unquote(value: str) -> str:
    """A scalar of the YAML subset of CITATION.cff, without its quotes and comment."""
    value = value.strip()
    if value[:1] in ('"', "'"):
        end = value.find(value[0], 1)
        return value[1:end] if end > 0 else value[1:]
    return re.sub(r"\s+#.*$", "", value).strip()


def read_cff(path: pathlib.Path) -> dict:
    """Top-level scalars and the list of authors of a CITATION.cff file.

    Reads the subset of YAML that the file uses: `key: value` lines at column 0, and under
    `authors:` list items `- key: value` with their continuation lines.
    """
    data: dict = {"authors": []}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw[0].isspace():
            key, _, value = raw.partition(":")
            section = key.strip()
            if value.strip() and not value.strip().startswith((">", "|")):
                data[section] = unquote(value)
            continue
        if section != "authors":
            continue
        item = raw.strip()
        if item.startswith("- "):
            data["authors"].append({})
            item = item[2:]
        key, _, value = item.partition(":")
        if data["authors"] and value.strip():
            data["authors"][-1][key.strip()] = unquote(value)
    return data


def name_key(given: str, family: str) -> str:
    return re.sub(r"[\s-]+", " ", f"{given} {family}").strip().casefold()


def spdx_license(path: pathlib.Path) -> str | None:
    # The class [:] keeps reuse lint from reading the pattern as a license tag of this file.
    m = re.search(r"SPDX-License-Identifier[:]\s*(\S+)", path.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def conf_values(path: pathlib.Path) -> dict:
    """String assignments at module level of docs/conf.py, read without running it."""
    values = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, ok: bool, what: str, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'}  {what}" + (f": {detail}" if detail and not ok else ""))
        self.failures += not ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--header", help="a generated fall_n/version.hh to check")
    ap.add_argument("--release", action="store_true",
                    help="require the plain version, without the -rc or -rc.N suffix")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    root = pathlib.Path(args.root)
    r = Report()

    try:
        cmake_text = (root / "CMakeLists.txt").read_text(encoding="utf-8")
        cff = read_cff(root / "CITATION.cff")
        codemeta = json.loads((root / "codemeta.json").read_text(encoding="utf-8"))
        zenodo = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
        conf = conf_values(root / "docs" / "conf.py")
        license_text = (root / "LICENSE").read_text(encoding="utf-8")
        template = (root / "cmake" / "version.hh.in").read_text(encoding="utf-8")
    except (OSError, ValueError, SyntaxError) as error:
        print(f"FAIL  cannot read the metadata: {error}")
        return 1

    # --- version ------------------------------------------------------------------------
    m = re.search(r"project\s*\(\s*fall_n\b[^)]*\bVERSION\s+(\d+)\.(\d+)\.(\d+)", cmake_text)
    r.check(bool(m), "CMakeLists.txt declares project(fall_n VERSION x.y.z)")
    if not m:
        return 1
    major, minor, patch = m.groups()
    version = f"{major}.{minor}.{patch}"
    print(f"      version of the project: {version}")
    expected = repr(version) if args.release else f"{version!r} or {version}-rc[.N]"

    def allowed(value) -> bool:
        if not isinstance(value, str) or not value.startswith(version):
            return False
        suffix = value[len(version):]
        return suffix == "" or (not args.release and PRERELEASE.fullmatch(suffix) is not None)

    meta_versions = {"CITATION.cff": cff.get("version"), "codemeta.json": codemeta.get("version"),
                     ".zenodo.json": zenodo.get("version")}
    for name, value in meta_versions.items():
        r.check(allowed(value), f"{name} version", f"{value!r}, expected {expected}")
    r.check(len(set(meta_versions.values())) == 1, "the three metadata files carry one version",
            ", ".join(f"{k} {v!r}" for k, v in meta_versions.items()))
    r.check(conf.get("release") == version, "docs/conf.py release",
            f"{conf.get('release')!r}, expected {version!r}")
    r.check(conf.get("version") == f"{major}.{minor}", "docs/conf.py version",
            f"{conf.get('version')!r}, expected '{major}.{minor}'")
    for part in ("MAJOR", "MINOR", "PATCH"):
        r.check(f"@PROJECT_VERSION_{part}@" in template,
                f"cmake/version.hh.in takes the {part.lower()} version from project()")
    if args.header:
        header = pathlib.Path(args.header).read_text(encoding="utf-8")
        for part, value in zip(("MAJOR", "MINOR", "PATCH"), (major, minor, patch)):
            hm = re.search(rf"#define\s+FALL_N_VERSION_{part}\s+(\d+)", header)
            r.check(bool(hm) and hm.group(1) == value, f"{args.header} FALL_N_VERSION_{part}",
                    f"{hm.group(1) if hm else None}, expected {value}")
        r.check(f'"{version}"' in header, f"{args.header} fall_n::version() returns {version}")

    # --- authors ------------------------------------------------------------------------
    cff_authors = cff["authors"]
    r.check(bool(cff_authors), "CITATION.cff lists authors")
    cff_names = [name_key(a.get("given-names", ""), a.get("family-names", "")) for a in cff_authors]
    meta_people = codemeta.get("author", [])
    meta_names = [name_key(a.get("givenName", ""), a.get("familyName", "")) for a in meta_people]
    r.check(meta_names == cff_names, "codemeta.json authors, in order",
            f"{meta_names} != {cff_names}")
    for a, b in zip(cff_authors, meta_people):
        orcid, meta_id = a.get("orcid"), b.get("@id")
        if orcid and meta_id:
            r.check(orcid == meta_id, f"ORCID of {a.get('family-names')}", f"{orcid} != {meta_id}")
        elif orcid or meta_id:
            r.check(False, f"ORCID of {a.get('family-names')}",
                    "given in only one of CITATION.cff and codemeta.json")
    zenodo_names = []
    for c in zenodo.get("creators", []):
        family, _, given = c.get("name", "").partition(",")
        zenodo_names.append(name_key(given, family))
    r.check(zenodo_names == cff_names, ".zenodo.json creators, in order",
            f"{zenodo_names} != {cff_names}")
    first = cff_names[0] if cff_names else None
    conf_author = re.sub(r"[\s-]+", " ", conf.get("author", "")).strip().casefold()
    r.check(conf_author == first, "docs/conf.py author is the first author",
            f"{conf.get('author')!r}")

    # --- license ------------------------------------------------------------------------
    spdx = cff.get("license")
    r.check(spdx in LICENSE_TITLES, "CITATION.cff license", f"{spdx!r}")
    meta_license = str(codemeta.get("license", "")).rstrip("/").rsplit("/", 1)[-1]
    r.check(meta_license == spdx, "codemeta.json license", f"{codemeta.get('license')!r}")
    r.check(zenodo.get("license") == spdx, ".zenodo.json license", f"{zenodo.get('license')!r}")
    title = LICENSE_TITLES.get(spdx, "")
    r.check(bool(title) and title in license_text[:400], "LICENSE holds the license text",
            f"expected {title!r} at its start")
    for rel in ("CMakeLists.txt", "docs/conf.py", "cmake/version.hh.in"):
        value = spdx_license(root / rel)
        r.check(value == spdx, f"{rel} SPDX-License-Identifier", f"{value!r}")

    print(f"{r.failures} failure(s)")
    return 1 if r.failures else 0


if __name__ == "__main__":
    sys.exit(main())
