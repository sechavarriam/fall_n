#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of tools/naming/port.py on a small archive written to a temporary directory.

A wrap batch qualifies a name and the batch after it renames the qualified name. The port
tool must apply them one pass each, in the order of tools/naming/applied.txt, so a ported
change reads with the final name.

Run: py -3.12 tools/naming/test_port.py   (exit 0 when every expectation holds)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent

HEADER = """#pragma once
namespace fall_n::algorithms {
struct CmaEsConfig { int lambda = 0; };
inline int cma_es_maximize(const CmaEsConfig& c) { return c.lambda; }
}
"""
BEFORE = """#include "algorithms/CmaEs.hh"
int f() { fall_n::algorithms::CmaEsConfig cfg; return 0; }
"""
AFTER = """#include "algorithms/CmaEs.hh"
int f() {
    fall_n::algorithms::CmaEsConfig cfg;
    cfg.lambda = 3;
    return fall_n::algorithms::cma_es_maximize(cfg);
}
"""
TABLE = """id,batch,kind,old,new,scope,docs,note,approved
t1,Xw,type,CmaEsConfig,fall_n::optim::CmaEsConfig,fall_n::algorithms,code,,yes
t2,Xw,function,cma_es_maximize,fall_n::optim::cma_es_maximize,fall_n::algorithms,code,,yes
t3,X,type,CmaEsConfig,fall_n::optim::CmaEsOptions,fall_n::optim,code,,yes
t4,X,member,lambda,num_offspring,class:CmaEsConfig,code,,yes
t5,X,function,cma_es_maximize,fall_n::optim::cma_es,fall_n::optim,code,,yes
"""
APPLIED = """# Batches applied on main, one id per line, in order.
Xw
X
"""


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   text=True)


def main():
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        archive, root = tmp / "archive", tmp / "root"
        (archive / "src" / "algorithms").mkdir(parents=True)
        git(archive, "init", "-q")
        git(archive, "config", "user.name", "test")
        git(archive, "config", "user.email", "test@example.invalid")
        (archive / "src" / "algorithms" / "CmaEs.hh").write_text(HEADER, newline="\n")
        (archive / "src" / "use.cpp").write_text(BEFORE, newline="\n")
        git(archive, "add", "-A")
        git(archive, "commit", "-q", "-m", "base")
        (archive / "src" / "use.cpp").write_text(AFTER, newline="\n")
        git(archive, "commit", "-q", "-am", "change")

        (root / "tools" / "naming").mkdir(parents=True)
        (root / "src").mkdir()
        (root / "src" / "use.cpp").write_text("", newline="\n")
        (root / "tools" / "naming" / "renames.csv").write_text(TABLE, newline="\n")
        (root / "tools" / "naming" / "applied.txt").write_text(APPLIED, newline="\n")

        out = tmp / "port.patch"
        p = subprocess.run([sys.executable, str(HERE / "port.py"), "--root", str(root),
                            "--archive", str(archive), "--commit", "HEAD", "--out", str(out)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout, p.stderr)
            return 1
        added = "".join(l[1:] for l in out.read_text().splitlines(keepends=True)
                        if l.startswith("+") and not l.startswith("+++"))
        for want in ("CmaEsOptions cfg", "cfg.num_offspring = 3", "cma_es(cfg)"):
            if want not in added:
                failures.append(f"missing {want!r}")
        for stale in ("CmaEsConfig", "cma_es_maximize", "algorithms::", ".lambda"):
            if stale in added:
                failures.append(f"stale {stale!r} left in the ported change")
        if "batches applied ['Xw', 'X']" not in p.stdout:
            failures.append("applied.txt comment words were read as batch ids")
    for f in failures:
        print("FAIL", f)
    print("test_port:", "ok" if not failures else f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
