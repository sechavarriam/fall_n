# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of leftover.py: py -3.12 tools/naming/test_leftover.py

A member row whose class the tree still spells with the old member name is reported as
`declared`; a member access in code no unit instantiates, to a member no class declares any
more, is reported as `dangling`; a clean tree reports nothing.
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
TABLE = """id,batch,kind,old,new,scope,docs,note,approved
1,L,member,get_coords,xi,class:Rule,code,,yes
2,L,member,get_weight,weight,class:Table,code,,yes
"""
LEFT = """#pragma once
struct Rule { double get_coords(int) const { return 0.0; } };
struct Table { double weight(int) const { return 1.0; } };
template <class T> double use(const T& t) {
    if constexpr (sizeof(T) > 64) { return t.get_weight(0); }
    return t.weight(0);
}
"""
CLEAN = """#pragma once
struct Rule { double xi(int) const { return 0.0; } };
struct Table { double weight(int) const { return 1.0; } };
template <class T> double use(const T& t) { return t.weight(0); }
"""


def run(text):
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "src").mkdir()
        (root / "tools/naming").mkdir(parents=True)
        (root / "src/rule.hh").write_text(text, encoding="utf-8", newline="\n")
        (root / "tools/naming/renames.csv").write_text(TABLE, encoding="utf-8", newline="\n")
        return subprocess.run([sys.executable, str(HERE / "leftover.py"), "--root", str(root),
                               "--batch", "L"], capture_output=True, text=True)


def main():
    failures = 0
    p = run(LEFT)
    if p.returncode != 1 or "declared  1:" not in p.stdout \
            or "dangling  src/rule.hh: line 5" not in p.stdout:
        print("leftover: expected a declared row and a dangling access\n" + p.stdout + p.stderr)
        failures += 1
    q = run(CLEAN)
    if q.returncode != 0 or "leftovers: 0" not in q.stdout:
        print("leftover: a clean tree reports nothing\n" + q.stdout + q.stderr)
        failures += 1
    print("leftover: ok" if not failures else f"leftover: {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
