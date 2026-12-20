#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of tools/naming/move.py on a small git tree written to a temporary directory.

Run: py -3.12 tools/naming/test_move.py   (exit 0 when every expectation holds)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
FILES = {
    "src/a/A.hh": """// A: moves alone.
#ifndef FALL_N_A_HH
#define FALL_N_A_HH
#include <vector>
#include "../d/D.hh"
namespace fall_n::x { struct A {}; }
inline int a0() { return 0; }\ninline int a1() { return 1; }\ninline int a2() { return 2; }\ninline int a3() { return 3; }\ninline int a4() { return 4; }\ninline int a5() { return 5; }\ninline int a6() { return 6; }\ninline int a7() { return 7; }\ninline int a8() { return 8; }\ninline int a9() { return 9; }\ninline int a10() { return 10; }\ninline int a11() { return 11; }\n#endif // FALL_N_A_HH
""",
    "src/b/B.hh": """#pragma once
#include "../a/A.hh"
#include "../c/C2.hh"
#include "../c/C1.hh"
struct B {};
""",
    "src/c/C1.hh": """#ifndef C1_HH
#define C1_HH
#include "../d/D.hh"
namespace fall_n::x { struct C1 {}; }
#endif
""",
    "src/c/C2.hh": """#ifndef C2_HH
#define C2_HH
#include "C1.hh"
#include "../d/D.hh"
namespace fall_n::x { struct C2 : C1 {}; }
#endif
""",
    "src/d/D.hh": """#pragma once
struct D {};
""",
    "src/e/E.hh": """#pragma once
struct E {};
""",
    "src/f/F.hh": """#pragma once
struct F {};
""",
    "header_files.hh": """#include "src/a/A.hh"
#include "src/e/E.hh"
""",
    "tests/test_c.cpp": """#include "doctest.h"
#include "src/c/C2.hh"
#include "header_files.hh"
""",
    "tests/support/doctest.h": "// stub\n",
    "tools/naming/destinations.csv": """current_file,new_file,namespace,status
a/A.hh,x/A.hh,x,public
c/C1.hh,x/C.hh,x,merge
c/C2.hh,x/C.hh,x,merge
d/D.hh,y/D.hh,y,public
e/E.hh,-,-,leaves
f/F.hh,-,-,delete
""",
}
EXPECT = {
    "include/fall_n/x/A.hh": """// A: moves alone.
#pragma once
#include <vector>
#include "src/d/D.hh"
namespace fall_n::x { struct A {}; }
inline int a0() { return 0; }\ninline int a1() { return 1; }\ninline int a2() { return 2; }\ninline int a3() { return 3; }\ninline int a4() { return 4; }\ninline int a5() { return 5; }\ninline int a6() { return 6; }\ninline int a7() { return 7; }\ninline int a8() { return 8; }\ninline int a9() { return 9; }\ninline int a10() { return 10; }\ninline int a11() { return 11; }\n""",
    "include/fall_n/x/C.hh": """#pragma once

#include "src/d/D.hh"
namespace fall_n::x { struct C1 {}; }

namespace fall_n::x { struct C2 : C1 {}; }
""",
    "src/b/B.hh": """#pragma once
#include <fall_n/x/A.hh>
#include <fall_n/x/C.hh>
struct B {};
""",
    "header_files.hh": """#include <fall_n/x/A.hh>
#include "src/e/E.hh"
""",
    "tests/test_c.cpp": """#include "doctest.h"
#include <fall_n/x/C.hh>
#include "header_files.hh"
""",
    "src/d/D.hh": FILES["src/d/D.hh"],
    "src/e/E.hh": FILES["src/e/E.hh"],
    "src/f/F.hh": FILES["src/f/F.hh"],
}
GONE = ["src/a/A.hh", "src/c/C1.hh", "src/c/C2.hh"]


def run(root, *args):
    return subprocess.run([sys.executable, str(HERE / "move.py"), "--root", str(root), *args],
                          capture_output=True, text=True, encoding="utf-8")


def main():
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for path, text in FILES.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8", newline="\n")
        for cmd in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"],
                    ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"]):
            subprocess.run(["git", "-C", str(root), *cmd], check=True)

        dry = run(root, "--namespaces", "x")
        if dry.returncode != 0 or "join: 1 files from 2 sources" not in dry.stdout:
            failures.append(f"dry run: {dry.stdout}{dry.stderr}")
        if (root / "include").exists():
            failures.append("dry run wrote files")

        res = run(root, "--namespaces", "x", "--write")
        if res.returncode != 0:
            failures.append(f"write failed: {res.stdout}{res.stderr}")
        for path, text in EXPECT.items():
            got = (root / path).read_text(encoding="utf-8") if (root / path).exists() else None
            if got != text:
                failures.append(f"{path}:\n--- expected\n{text}--- got\n{got}")
        for path in GONE:
            if (root / path).exists():
                failures.append(f"{path} still exists")
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                capture_output=True, text=True).stdout
        if "R  src/a/A.hh -> include/fall_n/x/A.hh" not in status:
            failures.append(f"A.hh not recorded as a rename:\n{status}")

    for f in failures:
        print("FAIL", f)
    print("ok" if not failures else f"{len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
