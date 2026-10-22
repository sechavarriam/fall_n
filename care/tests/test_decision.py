# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de la regla de decisión (precare.decision).

La matriz, las categorías y las prioridades esperadas se escriben aquí a mano a
partir del brief (§3 y §4) y del documento técnico; no se leen de las tablas.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import unittest
from datetime import datetime

import precare
from precare.decision import (
    categoria_no_estructural,
    categoria_por_r,
    categoria_prevalentes,
    evaluar,
    nivel_replicas_para,
    prioridad,
)
from precare.modelo import (
    CONDICIONES_PREVALENTES,
    NIVELES_NO_ESTRUCTURAL,
    NIVELES_REPLICAS,
    CondicionPrevalente,
    Elemento,
    ElementoNoEstructural,
    NoEstructural,
)
from precare.tablas import cargar_tablas
from tests import util

TABLAS = cargar_tablas()
AHORA = "2026-10-21T08:00:00-05:00"
ZONA = "pacifico_centro"

# Matriz banda x nivel del brief (§4), columnas bajo/medio/alto.
MATRIZ = {
    "leve": {"bajo": "A", "medio": "A", "alto": "A"},
    "ligero": {"bajo": "A", "medio": "A", "alto": "B"},
    "moderado": {"bajo": "B", "medio": "B", "alto": "C"},
    "severo": {"bajo": "C", "medio": "D", "alto": "D"},
    "colapso": {"bajo": "D", "medio": "D", "alto": "D"},
}
# Uso esencial con nivel alto: un nivel más (A->B, B->C, C->D; D se queda en D).
ESCALADA_ALTO = {"leve": "B", "ligero": "C", "moderado": "D", "severo": "D", "colapso": "D"}
R_TIPICO = {"leve": 0.97, "ligero": 0.85, "moderado": 0.70, "severo": 0.30, "colapso": 0.0}

# Clases de columnas dúctiles iguales en X y en Y para cada banda:
CLASES_POR_BANDA = {
    "leve": ["0", "0", "0", "0"],  # R = 4/4 = 1
    "ligero": ["0", "0", "I", "II"],  # (1 + 1 + 0,95 + 0,75)/4 = 3,70/4 = 0,925
    "moderado": ["II", "II", "II", "II"],  # 0,75
    "severo": ["III", "III", "III", "III"],  # 0,50
    "colapso": ["V", "V", "V", "V"],  # 0
}
R_POR_BANDA = {"leve": 1.0, "ligero": 0.925, "moderado": 0.75, "severo": 0.5, "colapso": 0.0}

# Prioridad del brief (§4): D alta; C alta si esencial, media si no; B media si esencial, baja si no; A baja.
PRIORIDAD = {
    ("D", True): "alta",
    ("D", False): "alta",
    ("C", True): "alta",
    ("C", False): "media",
    ("B", True): "media",
    ("B", False): "baja",
    ("A", True): "baja",
    ("A", False): "baja",
}

PALABRAS_VETADAS = ("segur", "habitab", "demol", "certific", "costo")


def columnas(clases: list[str], piso: int = 1, tipo: str = "columna_ductil", prefijo: str = "C") -> list[Elemento]:
    """Elementos con las mismas clases en X y en Y, todos con fotografía."""
    lista = []
    for d in ("X", "Y"):
        for i, c in enumerate(clases):
            ident = f"{prefijo}{piso}{d}{i}"
            lista.append(Elemento(ident, piso, d, tipo, c, fotos=[f"{ident}.jpg"]))
    return lista


def paneles(clase_danada: str, n: int = 20) -> list[Elemento]:
    """Paneles de madera: en X, n - 1 sin daño y uno con la clase dada; en Y, n sin daño."""
    lista = [Elemento(f"PX{i}", 1, "X", "panel_madera", "0") for i in range(n - 1)]
    lista.append(Elemento("PX-dano", 1, "X", "panel_madera", clase_danada, fotos=["px.jpg"]))
    lista += [Elemento(f"PY{i}", 1, "Y", "panel_madera", "0") for i in range(n)]
    return lista


def evaluar_con(insp, nivel: str = "bajo", tablas=TABLAS):
    return evaluar(insp, tablas, niveles={ZONA: nivel}, ahora=AHORA)


def escenario_rico():
    """Inspección con varias tipologías, condiciones y alertas (para las pruebas de determinismo)."""
    edif = util.edificacion(sistema="portico_cr_relleno", uso="educativa")
    elementos = [
        Elemento("P1X0", 1, "X", "columna_ductil", "II", fotos=["a.jpg"]),
        Elemento("P1X1", 1, "X", "columna_fragil", "III"),
        Elemento("P1X2", 1, "X", "muro_relleno", "I"),
        Elemento("P1Y0", 1, "Y", "muro_con_columnas", "I", q=5.5),
        Elemento("P1N0", 1, "X", "nudo", "IV", fotos=["n.jpg"]),
        Elemento("P2X0", 2, "X", "columna_ductil", "0"),
        Elemento("P2X1", 2, "X", "muro_tierra", "II", fotos=["t.jpg"]),
    ]
    prevalentes = [CondicionPrevalente("escaleras_salidas", "C")]
    ne = NoEstructural(
        elementos=[ElementoNoEstructural("cielo_raso", "moderado", riesgo_caida=True)],
        riesgo_caida=True,
        area_aislable=True,
        nivel="moderado",
        medida_inmediata="Retirar el cielo raso del pasillo",
    )
    return util.inspeccion(elementos=elementos, prevalentes=prevalentes, no_estructural=ne, edificacion=edif, id="INS-RICO-0001")


class PruebaMatriz(unittest.TestCase):
    def test_cada_celda_con_categoria_por_r(self):
        for banda, por_nivel in MATRIZ.items():
            for nivel, esperada in por_nivel.items():
                with self.subTest(banda=banda, nivel=nivel):
                    cat, b, explicacion = categoria_por_r(R_TIPICO[banda], nivel, util.edificacion(), TABLAS)
                    self.assertEqual((cat, b), (esperada, banda))
                    self.assertTrue(explicacion)

    def test_cada_celda_en_evaluar(self):
        for banda, por_nivel in MATRIZ.items():
            for nivel, esperada in por_nivel.items():
                with self.subTest(banda=banda, nivel=nivel):
                    res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA[banda])), nivel)
                    self.assertAlmostEqual(res.r_min, R_POR_BANDA[banda], places=12)
                    self.assertEqual(res.banda, banda)
                    self.assertEqual(res.nivel_replicas, nivel)
                    self.assertEqual(res.categoria_r, esperada)
                    self.assertEqual(res.categoria, esperada)
                    self.assertEqual(res.causa, "R")

    def test_bordes_de_las_bandas(self):
        bordes = [
            (1.0, "leve"),
            (0.95, "leve"),
            (0.9499999, "ligero"),
            (0.80, "ligero"),
            (0.7999999, "moderado"),
            (0.60, "moderado"),
            (0.5999999, "severo"),
            (1e-9, "severo"),
            (0.0, "colapso"),
        ]
        for r, banda in bordes:
            for nivel in NIVELES_REPLICAS:
                with self.subTest(r=r, nivel=nivel):
                    cat, b, _ = categoria_por_r(r, nivel, util.edificacion(), TABLAS)
                    self.assertEqual(b, banda)
                    self.assertEqual(cat, MATRIZ[banda][nivel])

    def test_bordes_exactos_desde_elementos(self):
        casos = [
            (["I", "I", "I"], 0.95, "leve"),  # 2,85/3 = 0,95
            (["I", "I", "III"], 0.80, "ligero"),  # 2,40/3 = 0,80
            (["0", "0", "0", "V", "V"], 0.60, "moderado"),  # 3/5 = 0,60
            (["V", "V"], 0.0, "colapso"),  # 0/2 = 0
        ]
        for clases, r, banda in casos:
            with self.subTest(clases=clases):
                res = evaluar_con(util.inspeccion(elementos=columnas(clases)), "bajo")
                self.assertEqual(res.r_min, r)
                self.assertEqual(res.banda, banda)
                self.assertEqual(res.categoria, MATRIZ[banda]["bajo"])

    def test_r_cero_siempre_d(self):
        alterada = copy.deepcopy(TABLAS)
        alterada.matriz_decision["colapso"] = {"bajo": "C", "medio": "C", "alto": "C"}
        for nivel in NIVELES_REPLICAS:
            with self.subTest(nivel=nivel):
                cat, banda, _ = categoria_por_r(0.0, nivel, util.edificacion(), alterada)
                self.assertEqual((cat, banda), ("D", "colapso"))

    def test_entradas_invalidas(self):
        for r in (-0.01, 1.01, float("nan"), "x", None):
            with self.subTest(r=r):
                with self.assertRaises(ValueError):
                    categoria_por_r(r, "bajo", util.edificacion(), TABLAS)
        with self.assertRaises(ValueError):
            categoria_por_r(0.9, "extremo", util.edificacion(), TABLAS)


class PruebaUsoEsencial(unittest.TestCase):
    def test_sube_un_nivel_con_nivel_alto(self):
        for uso in ("educativa", "salud"):
            for banda in MATRIZ:
                with self.subTest(uso=uso, banda=banda):
                    cat, _, _ = categoria_por_r(R_TIPICO[banda], "alto", util.edificacion(uso=uso), TABLAS)
                    self.assertEqual(cat, ESCALADA_ALTO[banda])

    def test_no_sube_con_medio_ni_bajo(self):
        for uso in ("educativa", "salud"):
            for nivel in ("bajo", "medio"):
                for banda in MATRIZ:
                    with self.subTest(uso=uso, nivel=nivel, banda=banda):
                        cat, _, _ = categoria_por_r(R_TIPICO[banda], nivel, util.edificacion(uso=uso), TABLAS)
                        self.assertEqual(cat, MATRIZ[banda][nivel])

    def test_usos_no_esenciales_no_suben(self):
        for uso in ("vivienda", "publica", "comercio", "otro"):
            for banda in MATRIZ:
                with self.subTest(uso=uso, banda=banda):
                    cat, _, _ = categoria_por_r(R_TIPICO[banda], "alto", util.edificacion(uso=uso), TABLAS)
                    self.assertEqual(cat, MATRIZ[banda]["alto"])

    def test_explicacion_del_escalamiento(self):
        _, _, explicacion = categoria_por_r(0.97, "alto", util.edificacion(uso="salud"), TABLAS)
        self.assertTrue(any("sube de A a B" in paso for paso in explicacion), explicacion)

    def test_escalamiento_en_evaluar(self):
        insp = util.inspeccion(elementos=columnas(CLASES_POR_BANDA["leve"]), edificacion=util.edificacion(uso="educativa"))
        res = evaluar_con(insp, "alto")
        self.assertEqual((res.categoria_r, res.categoria, res.causa, res.prioridad), ("B", "B", "R", "media"))


class PruebaMargenTipologias(unittest.TestCase):
    def test_margen_con_nivel_medio_o_alto(self):
        for sistema in ("acero", "madera", "bahareque", "tierra"):
            edif = util.edificacion(sistema=sistema)
            for nivel in ("medio", "alto"):
                for r, esperada in ((0.97, "B"), (0.9799999, "B"), (0.98, "A"), (0.99, "A"), (1.0, "A")):
                    with self.subTest(sistema=sistema, nivel=nivel, r=r):
                        self.assertEqual(categoria_por_r(r, nivel, edif, TABLAS)[0], esperada)
                # Banda ligero: con medio la matriz da A y el margen la deja en B; con alto la matriz ya da B.
                with self.subTest(sistema=sistema, nivel=nivel, r=0.85):
                    self.assertEqual(categoria_por_r(0.85, nivel, edif, TABLAS)[0], "B")

    def test_sin_margen_con_nivel_bajo(self):
        for sistema in ("acero", "madera", "bahareque", "tierra"):
            for r in (0.97, 0.85):
                with self.subTest(sistema=sistema, r=r):
                    self.assertEqual(categoria_por_r(r, "bajo", util.edificacion(sistema=sistema), TABLAS)[0], "A")

    def test_margen_no_aplica_a_otros_sistemas(self):
        for sistema in ("portico_cr", "portico_cr_relleno", "muro_cr", "mamposteria_confinada", "mamposteria_no_reforzada", "mixto"):
            with self.subTest(sistema=sistema):
                self.assertEqual(categoria_por_r(0.97, "medio", util.edificacion(sistema=sistema), TABLAS)[0], "A")

    def test_margen_en_evaluar(self):
        # En X, 19 paneles sin daño y uno de clase III: (19 + 0,30)/20 = 19,30/20 = 0,965 (banda leve).
        insp = util.inspeccion(elementos=paneles("III"), edificacion=util.edificacion(sistema="madera"))
        res = evaluar_con(insp, "medio")
        self.assertAlmostEqual(res.r_min, 0.965, places=12)
        self.assertEqual(res.banda, "leve")
        self.assertEqual((res.categoria_r, res.categoria, res.causa, res.prioridad), ("B", "B", "margen_tipologia", "baja"))
        self.assertEqual(res.medida_inmediata, "")

    def test_margen_en_el_umbral(self):
        # En X, uno de clase II: (19 + 0,60)/20 = 19,60/20 = 0,98 -> alcanza el margen y queda en A.
        insp = util.inspeccion(elementos=paneles("II"), edificacion=util.edificacion(sistema="madera"))
        res = evaluar_con(insp, "alto")
        self.assertEqual(res.r_min, 0.98)
        self.assertEqual((res.categoria, res.causa), ("A", "R"))

    def test_margen_y_uso_esencial(self):
        edif = util.edificacion(sistema="madera", uso="educativa")
        res = evaluar_con(util.inspeccion(elementos=paneles("III"), edificacion=edif), "medio")
        self.assertEqual((res.categoria, res.causa, res.prioridad), ("B", "margen_tipologia", "media"))
        # Con alto, la matriz da A, el uso esencial la sube a B y el margen ya no cambia nada: la causa es R.
        res = evaluar_con(util.inspeccion(elementos=paneles("III"), edificacion=edif), "alto")
        self.assertEqual((res.categoria, res.causa, res.prioridad), ("B", "R", "media"))


class PruebaPrevalentes(unittest.TestCase):
    def test_cada_condicion_fija_su_categoria(self):
        for codigo in CONDICIONES_PREVALENTES:
            for cat in ("C", "D"):
                with self.subTest(codigo=codigo, categoria=cat):
                    esperada = "D" if codigo == "colapso_parcial" else cat
                    self.assertEqual(categoria_prevalentes([CondicionPrevalente(codigo, cat)]), esperada)

    def test_colapso_parcial_siempre_d(self):
        for cat in ("C", "", "B", "A"):
            with self.subTest(categoria=cat):
                self.assertEqual(categoria_prevalentes([CondicionPrevalente("colapso_parcial", cat)]), "D")

    def test_la_mas_restrictiva(self):
        conds = [CondicionPrevalente("inclinacion", "C"), CondicionPrevalente("vecina_puede_caer", "D")]
        self.assertEqual(categoria_prevalentes(conds), "D")
        conds = [CondicionPrevalente("inclinacion", "C"), CondicionPrevalente("fuera_del_plano", "C")]
        self.assertEqual(categoria_prevalentes(conds), "C")

    def test_categoria_fuera_de_c_o_d_se_toma_como_c(self):
        for cat, esperada in (("B", "C"), ("A", "C"), ("", "C"), ("x", "C"), ("d", "D"), (" c ", "C")):
            with self.subTest(categoria=cat):
                self.assertEqual(categoria_prevalentes([CondicionPrevalente("inclinacion", cat)]), esperada)

    def test_sin_condiciones_y_codigo_desconocido(self):
        self.assertIsNone(categoria_prevalentes([]))
        with self.assertRaises(ValueError):
            categoria_prevalentes([CondicionPrevalente("grietas_en_vigas", "C")])

    def test_cada_condicion_prevalece_sobre_r_en_evaluar(self):
        for codigo in CONDICIONES_PREVALENTES:
            for cat in ("C", "D"):
                with self.subTest(codigo=codigo, categoria=cat):
                    esperada = "D" if codigo == "colapso_parcial" else cat
                    insp = util.inspeccion(
                        elementos=columnas(CLASES_POR_BANDA["leve"]),
                        prevalentes=[CondicionPrevalente(codigo, cat, fotos=["p.jpg"])],
                    )
                    res = evaluar_con(insp, "bajo")
                    self.assertEqual(res.categoria_r, "A")
                    self.assertEqual(res.categoria_prevalentes, esperada)
                    self.assertEqual(res.categoria, esperada)
                    self.assertEqual(res.causa, "prevalente")
                    self.assertEqual(res.medida_inmediata, "")


class PruebaNoEstructural(unittest.TestCase):
    def test_cada_regla(self):
        caida = ElementoNoEstructural("cielo_raso", "leve", riesgo_caida=True)
        casos = [
            ("nada", NoEstructural(), None),
            ("riesgo de caída", NoEstructural(riesgo_caida=True), "C"),
            ("riesgo de caída aislable", NoEstructural(riesgo_caida=True, area_aislable=True), "B"),
            ("riesgo en un elemento", NoEstructural(elementos=[caida]), "C"),
            ("riesgo en un elemento aislable", NoEstructural(elementos=[caida], area_aislable=True), "B"),
            ("gas o eléctrico", NoEstructural(gas_o_electrico=True), "C"),
            ("severo", NoEstructural(nivel="severo"), "B"),
            ("elemento severo", NoEstructural(elementos=[ElementoNoEstructural("fachada", "severo")]), "B"),
            ("pérdida de servicios", NoEstructural(perdida_servicios=True), "B"),
            ("moderado", NoEstructural(nivel="moderado"), None),
            ("leve", NoEstructural(nivel="leve"), None),
            ("aislable sin riesgo", NoEstructural(area_aislable=True), None),
            ("aislable y gas", NoEstructural(riesgo_caida=True, area_aislable=True, gas_o_electrico=True), "C"),
            ("severo y sin servicios", NoEstructural(nivel="severo", perdida_servicios=True), "B"),
        ]
        for nombre, ne, esperada in casos:
            with self.subTest(caso=nombre):
                self.assertEqual(categoria_no_estructural(ne, TABLAS)[0], esperada)

    def test_nunca_d_y_coincide_con_la_regla_escrita(self):
        variantes = [[]] + [
            [ElementoNoEstructural("cielo_raso", n, riesgo_caida=rc)] for n in NIVELES_NO_ESTRUCTURAL for rc in (False, True)
        ]
        for riesgo, aislable, gas, servicios in itertools.product((False, True), repeat=4):
            for nivel in NIVELES_NO_ESTRUCTURAL:
                for elementos in variantes:
                    ne = NoEstructural(
                        elementos=elementos,
                        riesgo_caida=riesgo,
                        area_aislable=aislable,
                        gas_o_electrico=gas,
                        nivel=nivel,
                        perdida_servicios=servicios,
                    )
                    # Regla del DT escrita de forma independiente.
                    hay_caida = riesgo or any(el.riesgo_caida for el in elementos)
                    severo = nivel == "severo" or any(el.nivel == "severo" for el in elementos)
                    if (hay_caida and not aislable) or gas:
                        esperada = "C"
                    elif hay_caida or severo or servicios:
                        esperada = "B"
                    else:
                        esperada = None
                    cat, _ = categoria_no_estructural(ne, TABLAS)
                    self.assertEqual(cat, esperada, ne)
                    self.assertNotEqual(cat, "D")

    def test_tope_en_c_aunque_las_tablas_pidan_d(self):
        alterada = copy.deepcopy(TABLAS)
        alterada.parametros["no_estructural"] = {
            "riesgo_caida": "D",
            "riesgo_caida_aislable": "D",
            "gas_o_electrico": "D",
            "severo_o_sin_servicios": "D",
            "maxima": "D",
        }
        for ne in (NoEstructural(riesgo_caida=True), NoEstructural(gas_o_electrico=True), NoEstructural(nivel="severo")):
            with self.subTest(ne=ne):
                self.assertEqual(categoria_no_estructural(ne, alterada)[0], "C")
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["leve"]), no_estructural=NoEstructural(gas_o_electrico=True)), "bajo", alterada)
        self.assertEqual(res.categoria, "C")

    def test_todo_no_estructural_con_r_leve_da_c(self):
        ne = NoEstructural(
            elementos=[ElementoNoEstructural("tanque", "severo", riesgo_caida=True)],
            riesgo_caida=True,
            gas_o_electrico=True,
            nivel="severo",
            perdida_servicios=True,
            fotos=["ne.jpg"],
        )
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["leve"]), no_estructural=ne), "alto")
        self.assertEqual((res.categoria_no_estructural, res.categoria, res.causa), ("C", "C", "no_estructural"))

    def test_texto_de_la_medida(self):
        casos = [
            (NoEstructural(gas_o_electrico=True), "Cortar el servicio de gas o de energía"),
            (NoEstructural(riesgo_caida=True, area_aislable=True), "Aislar el área de caída"),
            (NoEstructural(riesgo_caida=True), "Retirar o fijar los elementos que pueden caer"),
            (NoEstructural(nivel="severo"), "Reparar o retirar"),
            (NoEstructural(perdida_servicios=True), "Restablecer los servicios básicos"),
        ]
        for ne, fragmento in casos:
            with self.subTest(fragmento=fragmento):
                self.assertIn(fragmento, categoria_no_estructural(ne, TABLAS)[1])
        _, texto = categoria_no_estructural(NoEstructural(gas_o_electrico=True, medida_inmediata="Cerrar la llave"), TABLAS)
        self.assertTrue(texto.endswith("Medida registrada por el evaluador: Cerrar la llave."), texto)
        self.assertEqual(categoria_no_estructural(NoEstructural(medida_inmediata="Nada"), TABLAS), (None, ""))

    def test_nivel_invalido(self):
        with self.assertRaises(ValueError):
            categoria_no_estructural(NoEstructural(nivel="grave"), TABLAS)
        with self.assertRaises(ValueError):
            categoria_no_estructural(NoEstructural(elementos=[ElementoNoEstructural("vidrio", "total")]), TABLAS)


class PruebaPrioridad(unittest.TestCase):
    def test_cada_combinacion(self):
        for (cat, esencial), esperada in PRIORIDAD.items():
            with self.subTest(categoria=cat, esencial=esencial):
                edif = util.edificacion(uso="salud" if esencial else "vivienda")
                self.assertEqual(prioridad(cat, edif, TABLAS), esperada)

    def test_uso_publico_no_es_esencial(self):
        self.assertEqual(prioridad("C", util.edificacion(uso="publica"), TABLAS), "media")
        self.assertEqual(prioridad("C", util.edificacion(uso="educativa"), TABLAS), "alta")

    def test_categoria_invalida(self):
        with self.assertRaises(ValueError):
            prioridad("E", util.edificacion(), TABLAS)

    def test_prioridad_en_evaluar(self):
        insp = util.inspeccion(elementos=columnas(CLASES_POR_BANDA["severo"]), edificacion=util.edificacion(uso="salud"))
        res = evaluar_con(insp, "bajo")  # severo + bajo = C; esencial -> alta
        self.assertEqual((res.categoria, res.prioridad), ("C", "alta"))


class PruebaCausaYMedida(unittest.TestCase):
    def test_solo_r(self):
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["moderado"])), "bajo")
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("B", "R", ""))

    def test_solo_no_estructural(self):
        insp = util.inspeccion(elementos=columnas(CLASES_POR_BANDA["leve"]), no_estructural=NoEstructural(gas_o_electrico=True))
        res = evaluar_con(insp, "bajo")
        self.assertEqual((res.categoria_r, res.categoria_no_estructural, res.categoria), ("A", "C", "C"))
        self.assertEqual(res.causa, "no_estructural")
        self.assertIn("Cortar el servicio", res.medida_inmediata)
        self.assertIn("vuelve a A", res.medida_inmediata)
        self.assertIn("no es automática", res.medida_inmediata)

    def test_no_estructural_mas_restrictivo_que_r(self):
        insp = util.inspeccion(elementos=columnas(CLASES_POR_BANDA["moderado"]), no_estructural=NoEstructural(gas_o_electrico=True))
        res = evaluar_con(insp, "bajo")  # R da B, lo no estructural C
        self.assertEqual((res.categoria, res.causa), ("C", "no_estructural"))
        self.assertIn("vuelve a B", res.medida_inmediata)

    def test_empate_r_y_no_estructural(self):
        insp = util.inspeccion(elementos=columnas(CLASES_POR_BANDA["moderado"]), no_estructural=NoEstructural(perdida_servicios=True))
        res = evaluar_con(insp, "bajo")  # B y B
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("B", "R", ""))

    def test_empate_prevalente_y_r(self):
        insp = util.inspeccion(
            elementos=columnas(CLASES_POR_BANDA["severo"]),
            prevalentes=[CondicionPrevalente("escaleras_salidas", "C", fotos=["e.jpg"])],
        )
        res = evaluar_con(insp, "bajo")  # severo + bajo = C, condición C
        self.assertEqual((res.categoria, res.causa), ("C", "prevalente"))

    def test_empate_prevalente_y_no_estructural(self):
        insp = util.inspeccion(
            elementos=columnas(CLASES_POR_BANDA["leve"]),
            prevalentes=[CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"])],
            no_estructural=NoEstructural(gas_o_electrico=True),
        )
        res = evaluar_con(insp, "bajo")
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("C", "prevalente", ""))

    def test_empate_margen_y_no_estructural(self):
        insp = util.inspeccion(
            elementos=paneles("III"),
            edificacion=util.edificacion(sistema="madera"),
            no_estructural=NoEstructural(perdida_servicios=True),
        )
        res = evaluar_con(insp, "medio")  # margen B y no estructural B
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("B", "margen_tipologia", ""))

    def test_r_mas_restrictivo_que_prevalente(self):
        insp = util.inspeccion(
            elementos=columnas(CLASES_POR_BANDA["colapso"]),
            prevalentes=[CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"])],
        )
        res = evaluar_con(insp, "bajo")
        self.assertEqual((res.categoria, res.causa), ("D", "R"))

    def test_prevalente_mas_restrictivo_que_todo(self):
        insp = util.inspeccion(
            elementos=columnas(CLASES_POR_BANDA["leve"]),
            prevalentes=[CondicionPrevalente("inclinacion", "D", fotos=["i.jpg"])],
            no_estructural=NoEstructural(gas_o_electrico=True),
        )
        res = evaluar_con(insp, "bajo")
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("D", "prevalente", ""))


class PruebaSinElementos(unittest.TestCase):
    def comprobar_sin_r(self, res):
        self.assertIsNone(res.r_min)
        self.assertIsNone(res.piso_critico)
        self.assertIsNone(res.direccion_critica)
        self.assertEqual(res.r_por_piso, [])
        self.assertEqual(res.banda, "sin_r")
        sin = [a for a in res.alertas if a.codigo == "sin_elementos"]
        self.assertEqual(len(sin), 1)
        self.assertEqual(sin[0].severidad, "bloqueante")
        self.assertTrue(res.requiere_segundo_nivel)
        self.assertEqual(res.estado, "en_revision")

    def test_solo_nudos(self):
        elementos = [Elemento("N1", 1, "X", "nudo", "0"), Elemento("N2", 1, "Y", "nudo", "0")]
        res = evaluar_con(util.inspeccion(elementos=elementos), "bajo")
        self.comprobar_sin_r(res)
        self.assertEqual((res.categoria_r, res.categoria, res.causa), ("C", "C", "R"))

    def test_lista_vacia_y_q_cero(self):
        for elementos in ([], [Elemento("C1", 1, "X", "columna_ductil", "0", q=0.0)]):
            with self.subTest(elementos=elementos):
                res = evaluar_con(util.inspeccion(elementos=elementos), "bajo")
                self.comprobar_sin_r(res)
                self.assertEqual(res.categoria, "C")

    def test_otra_regla_puede_dar_d(self):
        insp = util.inspeccion(elementos=[], prevalentes=[CondicionPrevalente("colapso_parcial", "D", fotos=["c.jpg"])])
        res = evaluar_con(insp, "bajo")
        self.comprobar_sin_r(res)
        self.assertEqual((res.categoria, res.causa), ("D", "prevalente"))

    def test_uso_esencial_con_alto_no_sube_el_minimo(self):
        res = evaluar_con(util.inspeccion(elementos=[], edificacion=util.edificacion(uso="salud")), "alto")
        self.assertEqual(res.categoria, "C")

    def test_empate_con_no_estructural(self):
        res = evaluar_con(util.inspeccion(elementos=[], no_estructural=NoEstructural(gas_o_electrico=True)), "bajo")
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("C", "R", ""))


class PruebaNivelReplicas(unittest.TestCase):
    def test_zona_con_nivel(self):
        for nivel in NIVELES_REPLICAS:
            with self.subTest(nivel=nivel):
                self.assertEqual(nivel_replicas_para(util.inspeccion(), {ZONA: nivel}, TABLAS), (nivel, []))
        self.assertEqual(nivel_replicas_para(util.inspeccion(), {ZONA: " Alto "}, TABLAS), ("alto", []))

    def test_zona_sin_nivel_usa_alto_con_alerta(self):
        for niveles in (None, {}, {"narino_costa": "bajo"}, {ZONA: ""}):
            with self.subTest(niveles=niveles):
                nivel, alertas = nivel_replicas_para(util.inspeccion(), niveles, TABLAS)
                self.assertEqual(nivel, "alto")
                self.assertEqual([(a.codigo, a.severidad, a.referencia) for a in alertas], [("zona_sin_nivel", "advertencia", ZONA)])

    def test_inspeccion_sin_zona(self):
        nivel, alertas = nivel_replicas_para(util.inspeccion(zona_replicas=""), {ZONA: "bajo"}, TABLAS)
        self.assertEqual((nivel, alertas[0].codigo), ("alto", "zona_sin_nivel"))
        self.assertIn("no indica zona", alertas[0].mensaje)

    def test_nivel_por_defecto_sale_de_las_tablas(self):
        alterada = copy.deepcopy(TABLAS)
        alterada.parametros["nivel_replicas_por_defecto"] = "medio"
        self.assertEqual(nivel_replicas_para(util.inspeccion(), None, alterada)[0], "medio")

    def test_nivel_desconocido(self):
        with self.assertRaises(ValueError):
            nivel_replicas_para(util.inspeccion(), {ZONA: "extremo"}, TABLAS)

    def test_en_evaluar_sin_nivel(self):
        res = evaluar(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["ligero"])), TABLAS, ahora=AHORA)
        self.assertEqual((res.nivel_replicas, res.categoria), ("alto", "B"))  # ligero + alto = B
        self.assertIn("zona_sin_nivel", [a.codigo for a in res.alertas])
        self.assertTrue(res.requiere_segundo_nivel)


class PruebaFichaCompleta(unittest.TestCase):
    def test_versiones_huella_y_fecha(self):
        insp = util.inspeccion()
        res = evaluar_con(insp, "bajo")
        self.assertEqual(res.version_protocolo, precare.VERSION_PROTOCOLO)
        self.assertEqual(res.version_protocolo, "v0-lab")
        self.assertEqual(res.version_tablas, TABLAS.version)
        self.assertEqual(res.huella_entrada, insp.huella())
        self.assertEqual(res.calculado_en, AHORA)
        self.assertEqual((res.inspeccion_id, res.edificacion_id), (insp.id, insp.edificacion.id))

    def test_ahora_por_defecto_y_ahora_invalido(self):
        res = evaluar(util.inspeccion(), TABLAS, niveles={ZONA: "bajo"})
        self.assertIsNotNone(datetime.fromisoformat(res.calculado_en).tzinfo)
        with self.assertRaises(ValueError):
            evaluar(util.inspeccion(), TABLAS, niveles={ZONA: "bajo"}, ahora="21/10/2026")

    def test_estado_revision_y_aviso(self):
        nudo_iv = [Elemento("N1", 1, "X", "nudo", "IV", fotos=["n.jpg"])]  # alerta de advertencia
        casos = [
            # (nombre, elementos, nivel, categoría, requiere, aviso, estado)
            ("A sin alertas", columnas(CLASES_POR_BANDA["leve"]), "bajo", "A", False, False, "emitida"),
            ("B sin alertas", columnas(CLASES_POR_BANDA["moderado"]), "bajo", "B", False, False, "emitida"),
            ("C", columnas(CLASES_POR_BANDA["moderado"]), "alto", "C", True, True, "en_revision"),
            ("D", columnas(CLASES_POR_BANDA["severo"]), "alto", "D", True, True, "en_revision"),
            ("A con advertencia", columnas(CLASES_POR_BANDA["leve"]) + nudo_iv, "bajo", "A", True, False, "en_revision"),
            ("B con advertencia", columnas(CLASES_POR_BANDA["moderado"]) + nudo_iv, "bajo", "B", True, True, "en_revision"),
        ]
        for nombre, elementos, nivel, cat, requiere, aviso, estado in casos:
            with self.subTest(caso=nombre):
                res = evaluar_con(util.inspeccion(elementos=elementos), nivel)
                self.assertEqual(res.categoria, cat)
                self.assertEqual(res.requiere_segundo_nivel, requiere)
                self.assertEqual(res.aviso_provisional, aviso)
                self.assertEqual(res.estado, estado)

    def test_alertas_informativas_no_llevan_a_revision(self):
        # Mampostería no reforzada: sus muros usan los factores frágiles (alerta informativa) y no hay sistema mixto.
        elementos = columnas(["0", "0", "0"], tipo="muro_mamposteria")
        edif = util.edificacion(sistema="mamposteria_no_reforzada")
        res = evaluar_con(util.inspeccion(elementos=elementos, edificacion=edif), "bajo")
        self.assertEqual({a.severidad for a in res.alertas}, {"informativa"})
        self.assertEqual({a.codigo for a in res.alertas}, {"tipologia_sin_tabla_propia", "q_por_defecto"})
        self.assertFalse(res.requiere_segundo_nivel)
        self.assertEqual(res.estado, "emitida")

    def test_explicacion_en_lenguaje_claro(self):
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["moderado"])), "alto")
        self.assertTrue(all(isinstance(p, str) and p.strip() for p in res.explicacion))
        texto = " ".join(res.explicacion)
        self.assertIn("R = 0,750", texto)
        self.assertIn("«moderado»", texto)
        self.assertIn("Categoría final: C", texto)
        self.assertIn("aviso provisional", texto)
        self.assertIn("autoridad competente", res.explicacion[-1])

    def test_textos_sin_palabras_vetadas(self):
        insp_ne = util.inspeccion(
            elementos=columnas(CLASES_POR_BANDA["leve"]),
            no_estructural=NoEstructural(riesgo_caida=True, gas_o_electrico=True, nivel="severo", perdida_servicios=True),
        )
        escenarios = [
            evaluar_con(escenario_rico(), "medio"),
            evaluar_con(insp_ne, "alto"),
            evaluar_con(util.inspeccion(elementos=[]), "bajo"),
            evaluar(util.inspeccion(zona_replicas=""), TABLAS, ahora=AHORA),
            evaluar_con(util.inspeccion(elementos=paneles("III"), edificacion=util.edificacion(sistema="madera", uso="salud")), "medio"),
        ]
        for res in escenarios:
            textos = res.explicacion + [res.medida_inmediata] + [a.mensaje for a in res.alertas]
            for texto in textos:
                for palabra in PALABRAS_VETADAS:
                    with self.subTest(palabra=palabra, texto=texto[:60]):
                        self.assertNotIn(palabra, texto.lower())


class PruebaDeterminismo(unittest.TestCase):
    CODIGO = (
        "import json\n"
        "from precare.decision import evaluar\n"
        "from precare.tablas import cargar_tablas\n"
        "from tests.test_decision import AHORA, ZONA, escenario_rico\n"
        "insp = escenario_rico()\n"
        "r = evaluar(insp, cargar_tablas(), niveles={ZONA: 'medio'}, ahora=AHORA)\n"
        "print(json.dumps({'huella': insp.huella(), 'ficha': r.a_dict()}, sort_keys=True))\n"
    )

    def correr(self, semilla: int) -> dict:
        env = dict(os.environ, PYTHONHASHSEED=str(semilla))
        salida = subprocess.run(
            [sys.executable, "-c", self.CODIGO],
            cwd=str(util.RAIZ_CARE),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(salida.returncode, 0, salida.stderr)
        return json.loads(salida.stdout)

    def test_misma_entrada_misma_ficha(self):
        a = evaluar_con(escenario_rico(), "medio")
        b = evaluar_con(escenario_rico(), "medio")
        self.assertEqual(a.a_dict(), b.a_dict())

    def test_huella_es_el_sha256_del_contenido_canonico(self):
        insp = escenario_rico()
        texto = json.dumps(dataclasses.asdict(insp), sort_keys=True, ensure_ascii=False)
        esperada = hashlib.sha256(texto.encode("utf-8")).hexdigest()
        self.assertEqual(insp.huella(), esperada)
        self.assertRegex(insp.huella(), r"^[0-9a-f]{64}$")
        self.assertEqual(evaluar_con(insp, "medio").huella_entrada, esperada)

    def test_huella_cambia_con_el_contenido(self):
        base = escenario_rico()
        otra_clase = copy.deepcopy(base)
        otra_clase.elementos[0].clase = "III"
        otra_matricula = copy.deepcopy(base)
        otra_matricula.evaluador.matricula = "05202-999999"
        otra_fecha = copy.deepcopy(base)
        otra_fecha.fecha = "2026-10-22"
        huellas = {base.huella(), otra_clase.huella(), otra_matricula.huella(), otra_fecha.huella()}
        self.assertEqual(len(huellas), 4)

    def test_evaluar_no_modifica_la_inspeccion(self):
        insp = escenario_rico()
        antes, huella = dataclasses.asdict(insp), insp.huella()
        evaluar_con(insp, "medio")
        self.assertEqual(dataclasses.asdict(insp), antes)
        self.assertEqual(insp.huella(), huella)

    def test_igual_en_procesos_con_distinta_semilla_de_hash(self):
        insp = escenario_rico()
        local = {
            "huella": insp.huella(),
            "ficha": evaluar_con(insp, "medio").a_dict(),
        }
        local = json.loads(json.dumps(local, sort_keys=True))
        p1, p2 = self.correr(0), self.correr(4242)
        self.assertEqual(p1, p2)
        self.assertEqual(p1, local)

    def test_r_y_categoria_no_dependen_del_orden_de_captura(self):
        insp = escenario_rico()
        base = evaluar_con(insp, "medio")
        rng = random.Random(7)
        for _ in range(5):
            otra = copy.deepcopy(insp)
            rng.shuffle(otra.elementos)
            res = evaluar_con(otra, "medio")
            self.assertEqual(res.r_por_piso, base.r_por_piso)
            self.assertEqual(
                (res.r_min, res.piso_critico, res.direccion_critica, res.banda, res.categoria, res.causa, res.prioridad),
                (base.r_min, base.piso_critico, base.direccion_critica, base.banda, base.categoria, base.causa, base.prioridad),
            )
            self.assertEqual(sorted(a.codigo for a in res.alertas), sorted(a.codigo for a in base.alertas))



class PruebaCorrecciones(unittest.TestCase):
    """Reglas agregadas tras la revisión adversarial del prototipo."""

    def test_margen_por_el_tipo_de_los_elementos_en_un_sistema_mixto(self):
        # Paneles de madera (factores frágiles): con nivel medio la matriz da A para R >= 0,95, pero el margen de las
        # tipologías sin fragilidad propia exige R >= 0,98. Debe aplicarse igual con el sistema «mixto».
        for sistema in ("bahareque", "mixto"):
            with self.subTest(sistema=sistema):
                edif = util.edificacion(sistema=sistema)
                # Un panel de clase III: R = (19 + 0,30)/20 = 0,965 < 0,98 -> B por el margen.
                res = evaluar_con(util.inspeccion(elementos=paneles("III"), edificacion=edif), "medio")
                self.assertAlmostEqual(res.r_min, 0.965, places=12)
                self.assertEqual((res.categoria, res.causa), ("B", "margen_tipologia"))
        mixto = evaluar_con(util.inspeccion(elementos=paneles("III"), edificacion=util.edificacion(sistema="mixto")), "medio")
        self.assertIn("sistema_mixto", [a.codigo for a in mixto.alertas])
        self.assertTrue(mixto.requiere_segundo_nivel)
        self.assertTrue(any("tipologías sin fragilidad propia (panel de madera" in p for p in mixto.explicacion))
        # Un pórtico de concreto mixto sin tipos de esas tipologías no aplica el margen: R = 0,965 da A con nivel medio.
        columnas_mixto = [Elemento(f"C{i}{d}", 1, d, "columna_fragil", "0" if i else "III", fotos=[f"c{i}{d}.jpg"])
                          for d in ("X", "Y") for i in range(20)]
        res = evaluar_con(util.inspeccion(elementos=columnas_mixto, edificacion=util.edificacion(sistema="mixto")), "medio")
        self.assertAlmostEqual(res.r_min, 0.965, places=12)  # (19 + 0,30)/20
        self.assertEqual(res.categoria, "A")

    def test_zona_declarada_distinta_de_la_del_municipio(self):
        insp = util.inspeccion(zona_replicas="narino_costa")  # Quibdó: zona del municipio pacifico_centro
        niveles = {"narino_costa": "bajo", "pacifico_centro": "medio"}
        res = evaluar(insp, TABLAS, niveles, ahora=AHORA, zona_municipio="pacifico_centro")
        alertas = [a for a in res.alertas if a.codigo == "zona_distinta_del_municipio"]
        self.assertEqual(len(alertas), 1)
        self.assertEqual(alertas[0].severidad, "advertencia")
        self.assertIn("«medio», más alto que el usado («bajo»)", alertas[0].mensaje)
        self.assertEqual(res.nivel_replicas, "bajo")  # se usa el de la zona declarada; la revisión la confirma
        self.assertTrue(res.requiere_segundo_nivel)
        # Una zona declarada que no baja el nivel (el enjambre, alto) no lleva la alerta; sin zona del municipio, tampoco.
        enjambre = util.inspeccion(zona_replicas="enjambre_choco")
        res = evaluar(enjambre, TABLAS, {"enjambre_choco": "alto", "pacifico_centro": "medio"}, ahora=AHORA,
                      zona_municipio="pacifico_centro")
        self.assertNotIn("zona_distinta_del_municipio", [a.codigo for a in res.alertas])
        res = evaluar(insp, TABLAS, niveles, ahora=AHORA)
        self.assertNotIn("zona_distinta_del_municipio", [a.codigo for a in res.alertas])

    def test_amenaza_de_fondo_y_borde_de_banda_en_la_explicacion(self):
        # Todo en clase I: R = 0,95 exacto, el umbral de «leve».
        res = evaluar_con(util.inspeccion(elementos=columnas(["I", "I", "I", "I"])), "bajo")
        texto = " ".join(res.explicacion)
        self.assertIn("amenaza sísmica de fondo", texto)
        self.assertIn("justo en el borde entre las bandas «ligero» y «leve»", texto)
        self.assertEqual(res.banda, "leve")
        # Lejos del umbral no hay aviso de borde.
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["ligero"])), "bajo")  # R = 0,925
        self.assertNotIn("justo en el borde", " ".join(res.explicacion))

    def test_causa_no_estructural_que_vuelve_a_b(self):
        # R: X con II, II, III, I -> (0,75 + 0,75 + 0,50 + 0,95)/4 = 0,7375 (moderado), con nivel medio B;
        # riesgo de caída no aislable: C. La categoría final es C por lo no estructural y vuelve a B, no a A.
        ne = NoEstructural(riesgo_caida=True, area_aislable=False, nivel="moderado", fotos=["ne.jpg"],
                           medida_inmediata="Retirar el antepecho suelto")
        res = evaluar_con(util.inspeccion(elementos=columnas(["II", "II", "III", "I"]), no_estructural=ne), "medio")
        self.assertAlmostEqual(res.r_min, 0.7375, places=12)
        self.assertEqual((res.categoria_r, res.categoria_no_estructural, res.categoria, res.causa), ("B", "C", "C", "no_estructural"))
        self.assertIn("vuelve a B (Ocupación restringida)", res.medida_inmediata)
        texto = " ".join(res.explicacion)
        self.assertNotIn("La causa es solo no estructural", texto)
        self.assertIn("no basta para volver a la ocupación normal", texto)

    def test_empate_entre_r_y_lo_no_estructural_deja_las_medidas_en_la_explicacion(self):
        # R = 0,75 (moderado) con nivel bajo: B; riesgo de caída aislable: B. Empate: la causa es R.
        ne = NoEstructural(riesgo_caida=True, area_aislable=True, nivel="moderado", fotos=["ne.jpg"],
                           medida_inmediata="Retirar el antepecho suelto")
        res = evaluar_con(util.inspeccion(elementos=columnas(CLASES_POR_BANDA["moderado"]), no_estructural=ne), "bajo")
        self.assertEqual((res.categoria, res.causa, res.medida_inmediata), ("B", "R", ""))
        paso = next(p for p in res.explicacion if p.startswith("El daño no estructural da B"))
        self.assertIn("Aislar el área de caída", paso)
        self.assertIn("Retirar el antepecho suelto", paso)


if __name__ == "__main__":
    unittest.main()
