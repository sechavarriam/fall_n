# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Pruebas que solo pueden fallar via assert(), y por tanto pasan vacias
en la configuracion Release (-DNDEBUG) que usan todas las campanas.

Es el hallazgo central de la seccion 6 del paper F4, aqui como chequeo
ejecutable para que el numero se pueda re-derivar en vez de citarse de una
auditoria vieja.

Regla. Una fuente de prueba es VACIA en Release si usa assert() y no tiene
ningun otro camino para senalizar el fallo al proceso: ni devolver un codigo
distinto de cero, ni exit(), ni abort(), ni lanzar, ni una macro o funcion
de comprobacion propia (CHECK/check/expect/require).

Uso:  py -3.12 scripts/check_vacuous_tests.py [--list]
"""
import io
import os
import re
import sys

TESTS = r"C:\MyLibs\fall_n\tests"

USES_ASSERT = re.compile(r"(?<![\w:])assert\s*\(")

#  El analisis mira SOLO el cuerpo de main(). Un `return` dentro de una
#  funcion auxiliar no es una senal de fallo al proceso, y contarlo como tal
#  fue el error de la primera version de este chequeo.
ALT = [
    (r"\breturn\s+(?!0\s*;)", "main devuelve algo distinto de 0"),
    (r"\b(?:std::)?exit\s*\(\s*(?!0\s*\))", "exit() con codigo"),
    (r"\b(?:std::)?abort\s*\(", "abort()"),
    (r"\bthrow\b", "throw"),
    (r"\b(?:CHECK|EXPECT|REQUIRE|ASSERT_[A-Z]+)\s*\(", "macro de comprobacion"),
    (r"\bcheck\s*\(", "funcion check()"),
]


LAMBDA = re.compile(r"\[[^\]\[;{}]*\]\s*(?:\([^()]*\))?\s*"
                    r"(?:mutable\s*)?(?:->\s*[\w:<>,&*\s]+?)?\s*\{")


def strip_lambdas(body):
    """Quita el cuerpo de las lambdas.

    Un `return` dentro de una lambda devuelve de la lambda, no de main, y
    contarlo como senal de fallo fue el segundo error de este chequeo
    (detectado a mano sobre test_cyclic_protocol.cpp).
    """
    while True:
        m = LAMBDA.search(body)
        if not m:
            return body
        i = m.end() - 1
        depth = 0
        while i < len(body):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = body[:m.start()] + " " + body[i + 1:]


def main_body(src):
    """Cuerpo de main() por conteo de llaves. Cadena vacia si no hay main."""
    m = re.search(r"\bint\s+main\s*\([^)]*\)\s*\{", src)
    if not m:
        return ""
    i = m.end() - 1
    depth, start = 0, i
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    return src[start:]


def strip_cpp_comments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    return src


rows = []
for name in sorted(os.listdir(TESTS)):
    if not name.endswith(".cpp"):
        continue
    path = os.path.join(TESTS, name)
    src = strip_cpp_comments(io.open(path, encoding="utf-8",
                                     errors="replace").read())
    if not USES_ASSERT.search(src):
        continue
    body = main_body(src)
    if not body:
        continue                      # sin main: no es un caso ejecutable
    body = strip_lambdas(body)
    alts = [why for pat, why in ALT if re.search(pat, body)]
    rows.append((name, len(USES_ASSERT.findall(src)), alts))

vac = [r for r in rows if not r[2]]
print("fuentes de prueba que usan assert(): %d" % len(rows))
print("de ellas, VACIAS en Release (assert es su unica senal): %d" % len(vac))
print()
if "--list" in sys.argv:
    for name, n, _ in vac:
        print("  %-62s %2d assert()" % (name, n))
    print()
    print("  (con otra senal, no vacias:)")
    for name, n, alts in rows:
        if alts:
            print("  %-62s %2d assert()  <- %s" % (name, n, ", ".join(alts[:2])))
sys.exit(0)
