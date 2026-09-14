#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stagea SOLO algunos hunks de un fichero, sin git add -p (que es interactivo).

Uso:
    py -3.12 scripts/git_stage_hunks.py <fichero> <subcadena-de-cabecera> [...]
    py -3.12 scripts/git_stage_hunks.py --list <fichero>

Toma `git diff -- <fichero>` (arbol de trabajo contra el indice), conserva la
cabecera del diff y los hunks cuya linea `@@ ... @@` contiene alguna de las
subcadenas dadas, y aplica ese parche al indice con `git apply --cached`.
git apply localiza cada hunk por su contexto, asi que los desplazamientos de
linea que dejan los hunks omitidos no importan.

Existe porque un fichero puede mezclar dos cambios logicos que deben ir en
commits distintos, y porque el Bash tool de esta sesion colapsa las barras
invertidas, lo que hace inviable recortar parches con sed. Salida: los hunks
stageados y los que quedan en el arbol.
"""
import io
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(*args, **kw):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, **kw)


def split_diff(text):
    lines = text.splitlines(keepends=True)
    head, hunks, cur = [], [], None
    for ln in lines:
        if ln.startswith("@@"):
            cur = [ln]
            hunks.append(cur)
        elif cur is None:
            head.append(ln)
        else:
            cur.append(ln)
    return head, hunks


def main(argv):
    if len(argv) >= 2 and argv[0] == "--list":
        out = git("diff", "--", argv[1]).stdout.decode("utf-8", "replace")
        _, hunks = split_diff(out)
        for h in hunks:
            print(h[0].rstrip())
        return 0
    if len(argv) < 2:
        print(__doc__)
        return 2
    path, keys = argv[0], argv[1:]
    out = git("diff", "--", path).stdout.decode("utf-8", "replace")
    if not out.strip():
        print("sin diff en", path)
        return 1
    head, hunks = split_diff(out)
    chosen = [h for h in hunks if any(k in h[0] for k in keys)]
    if not chosen:
        print("ningun hunk coincide con", keys)
        for h in hunks:
            print("  ", h[0].rstrip())
        return 1
    missing = [k for k in keys if not any(k in h[0] for h in hunks)]
    if missing:
        print("AVISO: claves sin hunk:", missing)
    patch = "".join(head) + "".join("".join(h) for h in chosen)
    fd, tmp = tempfile.mkstemp(suffix=".patch")
    with io.open(fd, "w", encoding="utf-8", newline="") as fh:
        fh.write(patch)
    res = git("apply", "--cached", "--whitespace=nowarn", tmp)
    os.unlink(tmp)
    if res.returncode != 0:
        print("git apply --cached FALLO:")
        print(res.stderr.decode("utf-8", "replace"))
        return res.returncode
    staged = git("diff", "--cached", "--", path).stdout.decode("utf-8", "replace")
    left = git("diff", "--", path).stdout.decode("utf-8", "replace")
    print("stageados %d de %d hunks de %s" % (len(chosen), len(hunks), path))
    for h in split_diff(staged)[1]:
        print("  INDICE :", h[0].rstrip())
    for h in split_diff(left)[1]:
        print("  QUEDA  :", h[0].rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
