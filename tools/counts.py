# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Re-deriva las cifras estructurales que afirma el paper F4.

El paper sostiene que el marco se audita a si mismo, asi que sus propios
numeros deberian poder recalcularse en un comando. Esto lo hace, e imprime
OK o la diferencia. Las reglas de conteo estan escritas aqui porque son
parte del resultado: sin la regla, el numero no es verificable.

Uso:  py -3.12 scripts/check_f4_counts.py
Sale con 1 si alguna cifra no coincide.
"""
import io
import os
import re
import subprocess
import sys

#  Rutas relativas al repositorio, para que el chequeo corra desde un clon o
#  desde el zip del deposito. FALL_N_ROOT y FALL_N_BUILD permiten apuntar a
#  otro arbol u otro build.
ROOT = os.environ.get("FALL_N_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
TESTS = os.path.join(ROOT, "tests")
BUILD = os.environ.get("FALL_N_BUILD") or os.path.join(ROOT, "build-release")

#  El commit del snapshot lo nombra solo el manuscrito (\snapshotcommit en
#  papers/f4-falln-software/manuscript/main.tex). No se repite aqui porque un
#  archivo del repositorio no puede contener el hash del commit que lo
#  incluye; este script imprime el commit del arbol y el lector lo compara.

#  Cifra afirmada por el manuscrito (seccion donde aparece).
CLAIMS = {
    "fuentes en src/": 344,
    "archivos con declaracion virtual": 10,
    "declaraciones virtual (sin comentarios)": 130,
    "virtual puras (= 0 en la misma linea)": 77,
    "archivos sin ninguna virtual": 334,
    "dynamic_cast": 0,
    "definiciones de concept": 107,
    "headers con concept": 55,
    "static_assert en src/ y tests/ (sin comentarios)": 705,
    "drivers main_*.cpp en la raiz": 26,
    "scripts *.py en scripts/": 164,
    "casos registrados en ctest": 149,
    "casos unit": 122,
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
        #  Regla de la auditoria (ES B1): virtual y '= 0;' en la misma linea.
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
    """Commit corto del arbol, con -dirty si src/, tests/ o CMakeLists.txt
    difieren de el (archivos sin rastrear incluidos, que es como una cifra
    del paper llego a no corresponder a ningun commit)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"],
                             cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--",
                                "src", "tests", "CMakeLists.txt"],
                               cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
    except OSError:
        return "sin git"
    return sha + ("-dirty" if dirty else "")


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
    """Commit corto del arbol, con -dirty si alguna ruta que alimenta un
    conteo (src/, tests/, scripts/, CMakeLists.txt, main_*.cpp) difiere de
    el, archivos sin rastrear incluidos, que es como una cifra del paper
    llego a no corresponder a ningun commit. 'sin git' en un zip."""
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
        return "sin git"
    if not sha:
        return "sin git"
    return sha + ("-dirty" if dirty else "")


def cmake_count(label=None):
    """Casos registrados en CMakeLists.txt, sin build: llamadas a
    fall_n_add_test con los comentarios fuera, filtradas por LABEL. Es lo
    que un lector del deposito puede recontar sin configurar nada."""
    raw = io.open(os.path.join(ROOT, "CMakeLists.txt"), encoding="utf-8",
                  errors="replace").read()
    code = "\n".join(l.split("#")[0] for l in raw.splitlines())
    calls = re.findall(r"fall_n_add_test\s*\((.*?)\)", code, flags=re.S)
    if label:
        calls = [c for c in calls
                 if re.search(r"\bLABEL\s+%s\b" % label, c)]
    return len(calls)


def ctest_count(label=None):
    """ctest -N sobre el build si existe; si no, el registro de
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
    "fuentes en src/": len(sources),
    "archivos con declaracion virtual": len(virtual_files),
    "declaraciones virtual (sin comentarios)": virtual_decls,
    "archivos sin ninguna virtual": len(sources) - len(virtual_files),
    "dynamic_cast": dyn_casts,
    "definiciones de concept": concept_defs,
    "headers con concept": concept_headers,
    "virtual puras (= 0 en la misma linea)": pure_decls,
    "static_assert en src/ y tests/ (sin comentarios)":
        count_static_asserts(SRC) + count_static_asserts(TESTS),
    "drivers main_*.cpp en la raiz":
        len([f for f in os.listdir(ROOT)
             if f.startswith("main_") and f.endswith(".cpp")]),
    "scripts *.py en scripts/":
        len([f for f in os.listdir(os.path.join(ROOT, "scripts"))
             if f.endswith(".py")]),
    "casos registrados en ctest": ctest_count(),
    "casos unit": ctest_count("unit"),
}

print("arbol %s (el manuscrito nombra su commit en Data availability)"
      % git_state())
print()
bad = 0
for k, claimed in CLAIMS.items():
    got = measured[k]
    if got == claimed:
        print("  OK        %-42s %d" % (k, got))
    elif got < 0:
        print("  SIN DATO  %-42s (ctest no disponible)" % k)
    else:
        bad += 1
        print("  DIFIERE   %-42s paper %d, arbol %d" % (k, claimed, got))

print()
print("Nota. Las cifras son las del commit que nombra el manuscrito. Si el arbol\n"
      "de la cabecera es otro o esta -dirty, una DIFERENCIA puede ser deriva\n"
      "posterior y no un error del manuscrito. El recuento de casos vacios en\n"
      "Release se re-deriva aparte con scripts/check_vacuous_tests.py.")
sys.exit(1 if bad else 0)
