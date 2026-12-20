# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Parse translation units with clang++ -fsyntax-only, using the GCC compile database.

Configure first with the preset that drops the precompiled header, which Clang cannot read:
  cmake --preset tooling
Then:
  py -3.12 tools/lint/clang_parse.py [--db build-tooling/compile_commands.json] [file ...]
GCC-only flags are dropped, quoted -D values are unescaped, and GCC's omp.h is found
through -idirafter. Prints, per file, the return code and the first errors.
"""
import json
import shlex
import subprocess
import sys
import time

args = sys.argv[1:]
DB = "build-tooling/compile_commands.json"
if args[:1] == ["--db"]:
    DB, args = args[1], args[2:]
WANT = args or ["tests/mesh/cell.cpp", "tests/mat/ko_bathe.cpp",
                        "tests/fe2/consistency.cpp"]
GCC_ONLY = ("-fconcepts-diagnostics-depth", "-Wa,", "-fno-semantic-interposition",
            "-fdiagnostics-color", "-Wno-error=maybe-uninitialized", "-fno-fat-lto",
            "-flto", "-Wno-maybe-uninitialized", "-fmax-errors")

GCC_INCLUDE = subprocess.run(["g++", "-print-file-name=include"], capture_output=True,
                             text=True).stdout.strip()
db = json.load(open(DB, encoding="utf-8"))
for want in WANT:
    entry = next((e for e in db if e["file"].replace("\\", "/").endswith(want)), None)
    if entry is None:
        print(f"== {want}: not in database")
        continue
    args = entry.get("arguments") or shlex.split(entry["command"], posix=False)
    out = ["clang++"]
    skip = False
    for a in args[1:]:
        if skip:
            skip = False
            continue
        if a in ("-o",):
            skip = True
            continue
        if a == "-c" or a.startswith(GCC_ONLY):
            continue
        a = a.replace('\\"', '"')
        if a.startswith('"') and a.endswith('"'):
            a = a[1:-1]
        out.append(a)
    out += ["-fsyntax-only", "-ferror-limit=8", "-Wno-unknown-warning-option",
            "-Wno-unused-command-line-argument",
            "-idirafter", GCC_INCLUDE]
    t0 = time.time()
    p = subprocess.run(out, cwd=entry["directory"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    errs = [l for l in p.stderr.splitlines() if " error: " in l or "fatal error" in l]
    print(f"== {want}: rc={p.returncode} seconds={time.time() - t0:.0f} errors={len(errs)}")
    for l in errs[:8]:
        print("   " + l[:260])
