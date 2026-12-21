# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Recount the structural figures that the F4 paper states.

The paper states that the framework checks itself, so its own numbers should be
recountable with one command. This script recounts them and prints OK or the
difference for each. The counting rules are written here because they are part
of the result: without the rule, the number cannot be checked.

The figures are those of the snapshot tree that the manuscript names, with the
sources under src/, the scripts under scripts/ and the main_*.cpp drivers at the
root. Point FALL_N_ROOT at that tree; the tree of this release has neither src/
nor scripts/, and the script stops there.

Usage:  py -3.12 tools/counts.py
Exits with 1 if a figure does not match.
"""
import io
import os
import re
import subprocess
import sys

#  Paths relative to the repository, so that the check runs from a clone or
#  from the zip of the deposit. FALL_N_ROOT and FALL_N_BUILD point it at
#  another tree or another build.
ROOT = os.environ.get("FALL_N_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
TESTS = os.path.join(ROOT, "tests")
BUILD = os.environ.get("FALL_N_BUILD") or os.path.join(ROOT, "build-release")

#  Only the manuscript names the commit of the snapshot (\snapshotcommit in
#  papers/f4-falln-software/manuscript/main.tex). It is not repeated here
#  because a file of the repository cannot hold the hash of the commit that
#  contains it; this script prints the commit of the tree and the reader
#  compares the two.

#  Figure stated by the manuscript (the section where it appears).
CLAIMS = {
    "sources in src/": 344,
    "files with a virtual declaration": 10,
    "virtual declarations (comments removed)": 130,
    "pure virtual (= 0 on the same line)": 77,
    "files without any virtual": 334,
    "dynamic_cast": 0,
    "concept definitions": 107,
    "headers with a concept": 55,
    "static_assert in src/ and tests/ (comments removed)": 705,
    "main_*.cpp drivers at the root": 26,
    "*.py scripts in scripts/": 164,
    "cases registered in ctest": 149,
    "unit cases": 122,
}

VIRTUAL_DECL = re.compile(r"(?m)^\s*(?:\[\[[a-z_]+\]\]\s*)?virtual\b")
CONCEPT_DEF = re.compile(r"(?m)^\s*concept\s+[A-Za-z_]")


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.sub(r"//[^\n]*", " ", s)


def walk_sources():
    for dp, _dn, fn in os.walk(SRC):
        for f in fn:
            if f.endswith((".hh", ".cpp")):
                yield os.path.join(dp, f)


sources = list(walk_sources())
virtual_files, virtual_decls, dyn_casts = [], 0, 0
pure_decls = 0
concept_defs, concept_headers = 0, 0
for p in sources:
    raw = io.open(p, encoding="utf-8", errors="replace").read()
    code = strip_comments(raw)
    if VIRTUAL_DECL.search(raw):
        virtual_files.append(p)
        virtual_decls += len(re.findall(r"\bvirtual\b", code))
        #  Counting rule: virtual and '= 0;' on the same line.
        pure_decls += sum(1 for l in code.splitlines()
                          if re.search(r"\bvirtual\b", l)
                          and re.search(r"=\s*0\s*;", l))
    dyn_casts += len(re.findall(r"\bdynamic_cast\b", code))
    n = len(CONCEPT_DEF.findall(raw))
    if n and p.endswith(".hh"):
        concept_defs += n
        concept_headers += 1


def count_static_asserts(root):
    n = 0
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            if f.endswith((".hh", ".cpp")):
                raw = io.open(os.path.join(dp, f), encoding="utf-8",
                              errors="replace").read()
                n += len(re.findall(r"\bstatic_assert\s*\(",
                                    strip_comments(raw)))
    return n


def git_state():
    """Short commit of the tree, with -dirty when a path that feeds a count
    (src/, tests/, scripts/, CMakeLists.txt, main_*.cpp) differs from it,
    untracked files included, so that every figure belongs to a commit.
    'no git' for a zip."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"],
                             cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--",
                                "src", "tests", "scripts", "CMakeLists.txt",
                                "main_*.cpp"],
                               cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
    except OSError:
        return "no git"
    if not sha:
        return "no git"
    return sha + ("-dirty" if dirty else "")


def cmake_count(label=None):
    """Cases registered in CMakeLists.txt, without a build: the calls to
    fall_n_add_test with the comments removed, filtered by LABEL. A reader of
    the deposit can recount them without configuring anything."""
    raw = io.open(os.path.join(ROOT, "CMakeLists.txt"), encoding="utf-8",
                  errors="replace").read()
    code = "\n".join(l.split("#")[0] for l in raw.splitlines())
    calls = re.findall(r"fall_n_add_test\s*\((.*?)\)", code, flags=re.S)
    if label:
        calls = [c for c in calls
                 if re.search(r"\bLABEL\s+%s\b" % label, c)]
    return len(calls)


def ctest_count(label=None):
    """ctest -N over the build when it exists; otherwise the registry of
    CMakeLists.txt."""
    cmd = ["ctest", "-N"] + (["-L", label] if label else [])
    try:
        out = subprocess.run(cmd, cwd=BUILD, capture_output=True,
                             text=True).stdout
    except OSError:
        return cmake_count(label)
    n = len(re.findall(r"(?m)^\s+Test\s+#", out))
    return n if n else cmake_count(label)


measured = {
    "sources in src/": len(sources),
    "files with a virtual declaration": len(virtual_files),
    "virtual declarations (comments removed)": virtual_decls,
    "files without any virtual": len(sources) - len(virtual_files),
    "dynamic_cast": dyn_casts,
    "concept definitions": concept_defs,
    "headers with a concept": concept_headers,
    "pure virtual (= 0 on the same line)": pure_decls,
    "static_assert in src/ and tests/ (comments removed)":
        count_static_asserts(SRC) + count_static_asserts(TESTS),
    "main_*.cpp drivers at the root":
        len([f for f in os.listdir(ROOT)
             if f.startswith("main_") and f.endswith(".cpp")]),
    "*.py scripts in scripts/":
        len([f for f in os.listdir(os.path.join(ROOT, "scripts"))
             if f.endswith(".py")]),
    "cases registered in ctest": ctest_count(),
    "unit cases": ctest_count("unit"),
}

print("tree %s (the manuscript names its commit under Data availability)"
      % git_state())
print()
bad = 0
for k, claimed in CLAIMS.items():
    got = measured[k]
    if got == claimed:
        print("  OK        %-42s %d" % (k, got))
    elif got < 0:
        print("  NO DATA   %-42s (ctest not available)" % k)
    else:
        bad += 1
        print("  DIFFERS   %-42s paper %d, tree %d" % (k, claimed, got))

print()
print("Note. The figures are those of the commit that the manuscript names. If the\n"
      "tree in the header line is another one or is -dirty, a difference can be\n"
      "a later change and not an error of the manuscript. The count of vacuous\n"
      "test cases in Release is recounted apart with tools/check_tests.py\n"
      "(scripts/check_vacuous_tests.py in the snapshot tree).")
sys.exit(1 if bad else 0)
