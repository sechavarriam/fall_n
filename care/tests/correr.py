# SPDX-License-Identifier: GPL-3.0-or-later
"""Corre módulos de pruebas de pre-CaRe y resume cuántas pasaron, se saltaron o fallaron (lo usa CTest).

Uso, desde ``care/``::

    python -m tests.correr tests.test_documentos [tests.test_otro ...]

Imprime al final una línea ``RESUMEN`` con las pruebas, las saltadas (y el motivo
de cada una) y las fallas, para que los saltos no queden ocultos detrás del
«Passed» de CTest. Código de salida: 0 si todo pasó; 1 si alguna falló, o si se
saltó alguna y la variable ``PRECARE_SIN_SALTOS`` vale 1 (para exigir que el
entorno tenga XeLaTeX, openpyxl, pyxform y el ejecutable de fall_n); 77 si se
saltaron todas (CTest las muestra como «Not Run», ``SKIP_RETURN_CODE``).
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Sequence

CODIGO_TODAS_SALTADAS = 77


def main(argv: Sequence[str] | None = None) -> int:
    nombres = list(sys.argv[1:] if argv is None else argv)
    if not nombres:
        print("uso: python -m tests.correr tests.test_<modulo> [...]", file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromNames(nombres)
    resultado = unittest.TextTestRunner(verbosity=2).run(suite)
    saltadas = len(resultado.skipped)
    fallas = len(resultado.failures) + len(resultado.errors) + len(resultado.unexpectedSuccesses)
    print(
        f"RESUMEN {' '.join(nombres)}: pruebas={resultado.testsRun} pasaron={resultado.testsRun - saltadas - fallas} "
        f"saltadas={saltadas} fallas={fallas}"
    )
    for prueba, motivo in resultado.skipped:
        print(f"  SALTADA {prueba.id()}: {motivo}")
    if fallas or not resultado.wasSuccessful():
        return 1
    if saltadas and os.environ.get("PRECARE_SIN_SALTOS") == "1":
        print("  PRECARE_SIN_SALTOS=1: se exige que no haya pruebas saltadas")
        return 1
    if resultado.testsRun and saltadas == resultado.testsRun:
        return CODIGO_TODAS_SALTADAS
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
