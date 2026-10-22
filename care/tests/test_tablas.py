# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de las tablas versionadas y su validación (``precare.tablas``; control de calidad 1).

Cada regla de ``tablas.validar`` se prueba con una copia de las tablas v0-lab en
la que se rompe solo esa regla, en memoria o en un directorio temporal.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from precare.tablas import ErrorTablas, cargar_tablas, validar
from tests.util import RAIZ_CARE

V0 = RAIZ_CARE / "tablas" / "v0-lab"
TABLAS = cargar_tablas()


def alterada(**cambios):
    """Copia profunda de las tablas v0-lab con atributos cambiados por funciones."""
    t = copy.deepcopy(TABLAS)
    for nombre, funcion in cambios.items():
        funcion(getattr(t, nombre))
    return t


class PruebaValidar(unittest.TestCase):
    def test_las_tablas_v0_lab_son_validas(self):
        validar(TABLAS)
        self.assertEqual(TABLAS.version, "v0-lab")
        self.assertEqual(TABLAS.estado, "laboratorio")

    def test_tipo_desconocido(self):
        t = alterada(eta=lambda e: e.update(viga_inventada=dict(e["columna_ductil"])),
                     peso_q=lambda p: p.update(viga_inventada=1.0))
        with self.assertRaisesRegex(ErrorTablas, "Tipo de elemento desconocido"):
            validar(t)

    def test_eta_fuera_de_0_y_1(self):
        for valor in (1.2, -0.1):
            with self.subTest(valor=valor):
                t = alterada(eta=lambda e: e["columna_ductil"].update(I=valor))
                with self.assertRaisesRegex(ErrorTablas, "fuera de"):
                    validar(t)

    def test_eta_que_crece_con_la_clase(self):
        t = alterada(eta=lambda e: e["columna_ductil"].update(III=0.80))  # II = 0,75 < III = 0,80
        with self.assertRaisesRegex(ErrorTablas, "crece con la clase"):
            validar(t)

    def test_eta_sin_dano_distinto_de_uno(self):
        t = alterada(eta=lambda e: e["columna_fragil"].update({"0": 0.99}))
        with self.assertRaisesRegex(ErrorTablas, "sin daño debe tener eta = 1"):
            validar(t)

    def test_peso_negativo(self):
        t = alterada(peso_q=lambda p: p.update(columna_ductil=-1.0))
        with self.assertRaisesRegex(ErrorTablas, "Peso negativo"):
            validar(t)

    def test_banda_faltante_o_categoria_invalida(self):
        sin_banda = alterada(matriz_decision=lambda m: m.pop("severo"))
        with self.assertRaisesRegex(ErrorTablas, "no tiene la banda 'severo'"):
            validar(sin_banda)
        invalida = alterada(matriz_decision=lambda m: m["leve"].update(medio="E"))
        with self.assertRaisesRegex(ErrorTablas, "Categoría inválida"):
            validar(invalida)

    def test_umbrales_que_no_decrecen(self):
        for umbrales in ({"leve": 0.80, "ligero": 0.80, "moderado": 0.60}, {"leve": 1.2, "ligero": 0.8, "moderado": 0.6},
                         {"leve": 0.95, "ligero": 0.80, "moderado": 0.0}):
            with self.subTest(umbrales=umbrales):
                t = copy.deepcopy(TABLAS)
                t.parametros["umbrales_banda"] = umbrales
                with self.assertRaisesRegex(ErrorTablas, "deben decrecer"):
                    validar(t)


class PruebaBandas(unittest.TestCase):
    def test_bordes(self):
        # Convención del brief: un R igual al umbral va a la banda superior.
        casos = [
            (1.0, "leve"), (0.95, "leve"), (math.nextafter(0.95, 0.0), "ligero"), (0.80, "ligero"),
            (math.nextafter(0.80, 0.0), "moderado"), (0.60, "moderado"), (math.nextafter(0.60, 0.0), "severo"),
            (1e-12, "severo"), (0.0, "colapso"),
        ]
        for r, banda in casos:
            with self.subTest(r=r):
                self.assertEqual(TABLAS.banda(r), banda)

    def test_consultas_fuera_de_la_tabla(self):
        with self.assertRaises(ErrorTablas):
            TABLAS.factor_eta("viga_inventada", "I")
        with self.assertRaises(ErrorTablas):
            TABLAS.peso("viga_inventada")
        with self.assertRaises(ErrorTablas):
            TABLAS.categoria_por_banda("leve", "extremo")


class PruebaCargarTablas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def copia(self, nombre: str = "v9-prueba") -> Path:
        destino = self.dir / nombre
        shutil.copytree(V0, destino)
        manifest = json.loads((destino / "manifest.json").read_text(encoding="utf-8"))
        manifest["version"] = nombre
        (destino / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return destino

    def escribir_eta(self, ruta: Path, fila: dict[str, str]) -> Path:
        with ruta.open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(fila))
            escritor.writeheader()
            escritor.writerow(fila)
        return ruta

    def fila_derivada(self, **valores: str) -> dict[str, str]:
        fila = {"tipo": "columna_ductil", "clase_0": "1.00", "clase_I": "0.99", "clase_II": "0.90", "clase_III": "0.70",
                "clase_IV": "0.30", "clase_V": "0.00", "peso_q": "1", "tabla_propia": "no", "fuente": "prueba"}
        fila.update(valores)
        return fila

    def test_directorio_inexistente(self):
        with self.assertRaisesRegex(ErrorTablas, "No existe el directorio de tablas"):
            cargar_tablas(self.dir / "no_existe")
        with self.assertRaisesRegex(ErrorTablas, "No existe el directorio de tablas"):
            cargar_tablas("version_que_no_existe")

    def test_directorio_propio_con_otra_version(self):
        t = cargar_tablas(self.copia())
        self.assertEqual(t.version, "v9-prueba")
        self.assertEqual(t.eta, TABLAS.eta)

    def test_directorio_con_eta_invalida(self):
        destino = self.copia()
        texto = (destino / "eta.csv").read_text(encoding="utf-8")
        (destino / "eta.csv").write_text(texto.replace("columna_ductil,1.00,0.95,0.75", "columna_ductil,1.00,0.95,1.75"),
                                         encoding="utf-8")
        with self.assertRaisesRegex(ErrorTablas, "fuera de"):
            cargar_tablas(destino)

    def test_eta_alterna_valida(self):
        ruta = self.escribir_eta(self.dir / "eta_prueba.csv", self.fila_derivada())
        t = cargar_tablas(eta_alterna=ruta)
        self.assertEqual(t.version, "v0-lab+eta_prueba")
        self.assertEqual(t.eta["columna_ductil"], {"0": 1.0, "I": 0.99, "II": 0.9, "III": 0.7, "IV": 0.3, "V": 0.0})
        self.assertFalse(t.tabla_propia["columna_ductil"])
        self.assertEqual(t.eta["columna_fragil"], TABLAS.eta["columna_fragil"])  # solo se reemplaza la fila dada
        self.assertIn("eta_prueba.csv", t.notas[0])

    def test_eta_alterna_con_eta_mayor_que_uno_o_no_monotona(self):
        for nombre, cambios, mensaje in (
            ("eta_mayor.csv", {"clase_I": "1.05"}, "fuera de"),
            ("eta_no_monotona.csv", {"clase_IV": "0.80"}, "crece con la clase"),
        ):
            with self.subTest(nombre=nombre):
                ruta = self.escribir_eta(self.dir / nombre, self.fila_derivada(**cambios))
                with self.assertRaisesRegex(ErrorTablas, mensaje):
                    cargar_tablas(eta_alterna=ruta)


if __name__ == "__main__":
    unittest.main()
