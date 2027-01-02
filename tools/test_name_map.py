#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of tools/name_map.py on a small tree written to a temporary directory.

A rename row lists the entity whatever its docs column says: `code` renames the code only and
`comments` renames the comments as well, and both rename the entity. A row of a type and a row
of a member, one of each kind, must both reach the page. A member whose release name is qualified
moved to another type, and the page names that type as its owner.

Run: py -3.12 tools/test_name_map.py   (exit 0 when every expectation holds)
"""
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import name_map  # noqa: E402

FILES = {
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
t1,A,type,OldSolver,fall_n::solve::Solver,fall_n,code,,yes
t2,A,member,old_step,step,class:OldSolver,comments,,yes
t3,B,member,step,advance,class:OldSolver,comments,,yes
t4,A,member,old_force,force,class:OldSolver,code,,yes
t5,B,member,force,fall_n::Problem::force,class:OldSolver,code,,yes
""",
    "tools/naming/applied.txt": "A\nB\n",
    "tools/naming/destinations.csv": "current_file,new_file,namespace,status\n",
    "include/fall_n/solve/Solver.hh": """#pragma once
namespace fall_n::solve {
struct Solver { void advance(); };
}
namespace fall_n {
struct Problem { void force(); };
}
""",
}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in FILES.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        page = name_map.render(root)
    want = ["| `OldSolver` | `fall_n::solve::Solver` |",
            "| `old_step` | `advance` | `fall_n::solve::Solver` |",
            "| `old_force` | `force` | `fall_n::Problem` |"]
    missing = [w for w in want if w not in page]
    if missing:
        print(f"name_map: missing {missing}\n{page}")
        return 1
    print("test_name_map: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
