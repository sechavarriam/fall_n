# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas del enlace con el motor fall_n (``precare.calibracion``).

Las pruebas de integración, idealización, clases y eta usan curvas sintéticas
con valores esperados calculados a mano. Las de datos usan las corridas de
fall_n guardadas en ``care/calibracion/fall_n`` (solo de los especímenes
calibrados: los retirados por no tener δu admisible no dejan salidas). Las que
corren el binario real (corrida corta, paso de la monotónica y retiro) se saltan
si el ejecutable de fall_n (o sus bibliotecas) no está disponible o es otro build.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import io
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from precare import AVISO_LABORATORIO, pipeline
from precare import calibracion as cal
from precare.modelo import CLASES
from precare.tablas import cargar_tablas
from tests.util import RAIZ_CARE

DIR_FALLN = RAIZ_CARE / "calibracion" / "fall_n"
DIR_DERIVADAS = RAIZ_CARE / "tablas" / "derivadas"
OBLIGATORIOS = ("thesis", "tana90u7")
"""Columna de referencia interna del motor (δu = límite declarado) y ensayo publicado con δu por 0,8 Vmax."""
CALIBRADOS = tuple(
    sorted(p.name for p in DIR_FALLN.iterdir() if p.is_dir() and not p.name.startswith("."))
) if DIR_FALLN.is_dir() else ()
FUENTES_MOTOR = RAIZ_CARE.parent / "src" / "validation"
DOC_PLAN = RAIZ_CARE.parent / "doc" / "ch88_validation_reboot_master_plan.tex"
GUION_200 = RAIZ_CARE.parent / "scripts" / "run_reduced_rc_internal_hysteresis_200mm.py"
MAIN_BENCHMARK = RAIZ_CARE.parent / "main_reduced_rc_column_reference_benchmark.cpp"
DOC_CORRIDA_200 = RAIZ_CARE.parent / "doc" / "figures" / "validation_reboot" / "internal_hysteresis_200mm_summary.json"

_EXE_DISPONIBLE: bool | None = None


def exe_disponible() -> bool:
    global _EXE_DISPONIBLE
    if _EXE_DISPONIBLE is None:
        _EXE_DISPONIBLE = cal.ejecutable_disponible()
    return _EXE_DISPONIBLE


def muestrear(nodos: list[tuple[float, float]], paso: int, escala: int) -> tuple[list[float], list[float]]:
    """Curva lineal por tramos muestreada en δ = i/escala (los nodos caen en la malla)."""
    d_fin = nodos[-1][0]
    n = round(d_fin * escala)
    delta = [i / escala for i in range(0, n + 1, paso)]
    fuerza = []
    for x in delta:
        for (x0, y0), (x1, y1) in zip(nodos, nodos[1:]):
            if x <= x1 + 1e-15:
                fuerza.append(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
                break
    return delta, fuerza


def curva_csv(ruta: Path) -> tuple[list[float], list[float]]:
    """Lectura independiente de ``comparison_hysteresis.csv`` (m, kN, carga positiva)."""
    with ruta.open(encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    return [float(f["drift_m"]) for f in filas], [-1000.0 * float(f["base_shear_MN"]) for f in filas]


def filas_csv(ruta: Path) -> list[dict[str, str]]:
    """Filas de un CSV del motor como texto (sin convertir los números)."""
    with ruta.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sin_marcas_latex(texto: str) -> str:
    """Frase de doc/ch88 sin las marcas de LaTeX de las frases citadas (matemática en línea, mm, texttt, guion bajo)."""
    texto = texto.replace(r"\,\mathrm{mm}", " mm").replace(r"\(", "").replace(r"\)", "").replace(r"\_", "_")
    texto = re.sub(re.escape(r"\texttt{") + r"([^}]*)\}", r"\1", texto)
    return " ".join(texto.split())


def delta_u_a_mano(d: list[float], v: list[float]) -> float | None:
    """Primer δ posterior al máximo global con V <= 0,8 Vmax (lineal entre muestras), o None."""
    v_max = max(v)
    i = v.index(v_max)
    j = next((k for k in range(i + 1, len(v)) if v[k] <= 0.8 * v_max), None)
    if j is None:
        return None
    return d[j - 1] + (0.8 * v_max - v[j - 1]) * (d[j] - d[j - 1]) / (v[j] - v[j - 1])


def traza_de(clave: str) -> dict:
    return json.loads((DIR_DERIVADAS / f"eta_falln_{clave}.json").read_text(encoding="utf-8"))


class TestIntegracionTrapecio(unittest.TestCase):
    def test_lineal_en_malla_irregular_es_exacta(self):
        # ∫0^2 (3x + 2) dx = 1,5·4 + 2·2 = 10
        x = [0.0, 0.3, 0.7, 1.5, 2.0]
        y = [3.0 * v + 2.0 for v in x]
        self.assertAlmostEqual(cal.integrar_trapecio(x, y), 10.0, places=12)

    def test_triangulo(self):
        # Base 3 y altura 2: área 3
        self.assertAlmostEqual(cal.integrar_trapecio([0.0, 1.0, 3.0], [0.0, 2.0, 0.0]), 3.0, places=12)

    def test_cuadratica_con_error_cerrado(self):
        # Trapecio compuesto de x² en [0, 1] con n tramos iguales: 1/3 + 1/(6 n²)
        for n in (4, 10):
            x = [i / n for i in range(n + 1)]
            y = [v * v for v in x]
            self.assertAlmostEqual(cal.integrar_trapecio(x, y), 1.0 / 3.0 + 1.0 / (6.0 * n * n), places=12)

    def test_lazo_cerrado_da_el_area_con_signo(self):
        # Paralelogramo (0,0)->(2,2)->(3,2)->(1,0)->(0,0): base 1 y altura 2, área 2 (horario)
        x = [0.0, 2.0, 3.0, 1.0, 0.0]
        y = [0.0, 2.0, 2.0, 0.0, 0.0]
        self.assertAlmostEqual(cal.integrar_trapecio(x, y), 2.0, places=12)
        self.assertAlmostEqual(cal.integrar_trapecio(x[::-1], y[::-1]), -2.0, places=12)

    def test_longitudes_distintas(self):
        with self.assertRaises(ValueError):
            cal.integrar_trapecio([0.0, 1.0], [0.0])


class TestLeerCurva(unittest.TestCase):
    def test_invierte_el_signo_y_pasa_a_kn(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "comparison_hysteresis.csv"
            ruta.write_text(
                "step,p,drift_m,base_shear_MN\n0,0,0,0\n1,0.5,1.0e-03,-2.5e-02\n2,1,2.0e-03,-4.0e-02\n",
                encoding="utf-8",
            )
            delta, fuerza = cal.leer_curva(ruta)
        self.assertEqual(delta, [0.0, 0.001, 0.002])
        self.assertAlmostEqual(fuerza[1], 25.0, places=12)
        self.assertAlmostEqual(fuerza[2], 40.0, places=12)


class TestIdealizacion(unittest.TestCase):
    def test_curva_con_degradacion(self):
        # Nodos (0,0), (0,010; 80), (0,020; 100), (0,060; 70) kN, muestreados cada 1 mm.
        # 0,75 Vmax = 75 kN en el primer tramo (pendiente 8000 kN/m): δ = 0,009375 m,
        # K = 75/0,009375 = 8000 kN/m y δy = 100/8000 = 0,0125 m.
        # 0,8 Vmax = 80 kN en la rama descendente (pendiente -750 kN/m): δu = 0,02 + 20/750.
        # Et = 0,5·0,01·80 + 0,01·(80+100)/2 + (20/750)·(100+80)/2 = 0,4 + 0,9 + 2,4 = 3,7 kJ.
        delta, fuerza = muestrear([(0.0, 0.0), (0.010, 80.0), (0.020, 100.0), (0.060, 70.0)], 1, 1000)
        r = cal.idealizar(delta, fuerza, altura_m=2.0)
        self.assertAlmostEqual(r["v_max_kn"], 100.0, places=9)
        self.assertAlmostEqual(r["delta_v_max_m"], 0.020, places=12)
        self.assertAlmostEqual(r["delta_secante_m"], 0.009375, places=12)
        self.assertAlmostEqual(r["k_secante_kn_m"], 8000.0, places=6)
        self.assertAlmostEqual(r["delta_y_m"], 0.0125, places=12)
        self.assertAlmostEqual(r["delta_u_m"], 0.02 + 20.0 / 750.0, places=12)
        self.assertEqual(r["criterio_delta_u"], "0,8 Vmax")
        self.assertAlmostEqual(r["mu_u"], (0.02 + 20.0 / 750.0) / 0.0125, places=9)
        self.assertAlmostEqual(r["et_kj"], 3.7, places=9)
        self.assertAlmostEqual(r["deriva_y"], 0.0125 / 2.0, places=12)
        # Caída más honda respecto del máximo previo: el último punto, 70/100 (máximo previo en 0,02 m).
        self.assertAlmostEqual(r["menor_fraccion_maximo_previo"], 0.70, places=12)
        self.assertAlmostEqual(r["delta_menor_fraccion_m"], 0.060, places=12)
        self.assertAlmostEqual(r["delta_maximo_previo_m"], 0.020, places=12)

    def test_sin_degradacion_usa_el_limite_declarado(self):
        # Nodos (0,0), (0,01; 100), (0,05; 110); límite 0,04 m: V(0,04) = 107,5 kN = Vmax.
        # 0,75·107,5 = 80,625 kN en el tramo elástico (10 000 kN/m): δ = 0,0080625 m y
        # δy = 0,0080625/0,75 = 0,01075 m. Et = 0,5·0,01·100 + 0,03·(100+107,5)/2 = 3,6125 kJ.
        delta, fuerza = muestrear([(0.0, 0.0), (0.01, 100.0), (0.05, 110.0)], 1, 1000)
        r = cal.idealizar(delta, fuerza, delta_limite=0.04)
        self.assertEqual(r["criterio_delta_u"], "limite declarado")
        self.assertAlmostEqual(r["delta_u_m"], 0.04, places=12)
        self.assertAlmostEqual(r["v_max_kn"], 107.5, places=9)
        self.assertAlmostEqual(r["delta_y_m"], 0.01075, places=12)
        self.assertAlmostEqual(r["et_kj"], 3.6125, places=9)
        self.assertEqual(r["menor_fraccion_maximo_previo"], 1.0)
        self.assertIsNone(r["delta_menor_fraccion_m"])
        sin_limite = cal.idealizar(delta, fuerza)
        self.assertEqual(sin_limite["criterio_delta_u"], "fin de la curva")
        self.assertAlmostEqual(sin_limite["delta_u_m"], 0.05, places=12)
        self.assertAlmostEqual(sin_limite["v_max_kn"], 110.0, places=9)

    def test_caida_local_que_no_llega_a_0_8_no_da_delta_u(self):
        # Nodos (0,0), (0,01; 100), (0,02; 90), (0,04; 120): cae al 90 % del máximo previo (0,01 m) en 0,02 m
        # y luego supera ese máximo; el máximo global (120 kN) es el último punto: no hay rama posterior al pico.
        delta, fuerza = muestrear([(0.0, 0.0), (0.01, 100.0), (0.02, 90.0), (0.04, 120.0)], 1, 1000)
        r = cal.idealizar(delta, fuerza)
        self.assertEqual(r["criterio_delta_u"], "fin de la curva")
        self.assertAlmostEqual(r["v_max_kn"], 120.0, places=9)
        self.assertAlmostEqual(r["delta_v_max_m"], 0.04, places=12)
        self.assertAlmostEqual(r["menor_fraccion_maximo_previo"], 0.90, places=12)
        self.assertAlmostEqual(r["delta_menor_fraccion_m"], 0.02, places=12)
        self.assertAlmostEqual(r["delta_maximo_previo_m"], 0.01, places=12)

    def test_curvas_invalidas(self):
        delta, fuerza = muestrear([(0.0, 0.0), (0.01, 100.0), (0.05, 110.0)], 1, 1000)
        with self.assertRaises(cal.ErrorCalibracion):
            cal.idealizar(delta, fuerza, delta_limite=0.06)
        with self.assertRaises(cal.ErrorCalibracion):
            cal.idealizar([0.0, 0.002, 0.001, 0.003], [0.0, 1.0, 2.0, 3.0])


class TestDeltaUAdmisible(unittest.TestCase):
    """``idealizar_especimen``: δu por 0,8 Vmax o límite declarado; sin ninguno, el espécimen no se calibra."""

    SUBE = [(0.0, 0.0), (0.01, 100.0), (0.02, 90.0), (0.04, 120.0)]
    BAJA = [(0.0, 0.0), (0.01, 100.0), (0.02, 100.0), (0.04, 60.0)]

    def test_ensayo_sin_degradacion_no_tiene_delta_u(self):
        esp = dataclasses.replace(cal.ESPECIMENES["saatu6"], alcance_mm=40.0)
        self.assertIsNone(esp.delta_limite_mm)
        with self.assertRaises(cal.SinDeltaUAdmisible) as ctx:
            cal.idealizar_especimen(esp, muestrear(self.SUBE, 1, 1000))
        self.assertIn("no baja a 0,8 Vmax", str(ctx.exception))
        self.assertIn("no tiene tabla derivada", str(ctx.exception))

    def test_ensayo_con_degradacion(self):
        # Vmax = 100 kN (primer máximo, 0,01 m); 80 kN en la rama (0,02; 100)-(0,04; 60), de -2000 kN/m: δu = 0,03 m.
        esp = dataclasses.replace(cal.ESPECIMENES["saatu6"], alcance_mm=40.0)
        r = cal.idealizar_especimen(esp, muestrear(self.BAJA, 1, 1000))
        self.assertEqual(r["criterio_delta_u"], "0,8 Vmax")
        self.assertAlmostEqual(r["delta_u_m"], 0.03, places=12)
        self.assertAlmostEqual(r["deriva_u"], 0.03 / esp.altura_m, places=12)

    def test_limite_declarado_solo_con_limite(self):
        esp = dataclasses.replace(cal.ESPECIMENES["thesis"], alcance_mm=40.0, delta_limite_mm=40.0)
        r = cal.idealizar_especimen(esp, muestrear(self.SUBE, 1, 1000))
        self.assertEqual(r["criterio_delta_u"], "limite declarado")
        self.assertAlmostEqual(r["delta_u_m"], 0.04, places=12)

    def test_envolvente_que_no_llega_al_alcance(self):
        esp = dataclasses.replace(cal.ESPECIMENES["saatu6"], alcance_mm=50.0)
        with self.assertRaises(cal.ErrorCalibracion) as ctx:
            cal.idealizar_especimen(esp, muestrear(self.BAJA, 1, 1000))
        self.assertNotIsInstance(ctx.exception, cal.SinDeltaUAdmisible)
        self.assertIn("alcance", str(ctx.exception))


class TestClasesPorDuctilidad(unittest.TestCase):
    IDEAL = {"delta_y_m": 0.01, "delta_u_m": 0.08, "mu_u": 8.0, "criterio_delta_u": "limite declarado"}

    def test_limites_de_clase(self):
        esperado = {
            0.0: "0", 0.005: "I", 0.01: "I", 0.0101: "II", 0.02: "II", 0.03: "III", 0.04: "III",
            0.0401: "IV", 0.0799: "IV", 0.08: "V", 0.1: "V",
        }
        for delta, clase in esperado.items():
            self.assertEqual(cal.clase_por_ductilidad(delta, self.IDEAL), clase, delta)

    def test_valores_representativos(self):
        reps = cal.ductilidades_representativas(self.IDEAL)
        esperado = {"I": 0.5, "II": 1.5, "III": 3.0, "IV": 6.0, "V": 8.0}
        for clase, mu in esperado.items():
            self.assertAlmostEqual(reps[clase]["mu_representativa"], mu, places=12)
            self.assertEqual(cal.clase_por_ductilidad(mu * 0.01, self.IDEAL), clase)

    def test_clase_iv_vacia_si_mu_u_no_pasa_de_4(self):
        ideal = {"delta_y_m": 0.01, "delta_u_m": 0.03, "mu_u": 3.0, "criterio_delta_u": "0,8 Vmax"}
        reps = cal.ductilidades_representativas(ideal)
        self.assertTrue(reps["IV"]["vacia"])
        self.assertIsNone(reps["IV"]["mu_representativa"])
        self.assertAlmostEqual(reps["III"]["mu_representativa"], 2.5, places=12)
        self.assertEqual(cal.clase_por_ductilidad(0.0299, ideal), "III")
        self.assertEqual(cal.clase_por_ductilidad(0.03, ideal), "V")

    def test_plan_de_ciclos(self):
        plan = cal.plan_de_ciclos(self.IDEAL, delta_limite_mm=80.0)
        # Representativos en μ = 0,5; 1,5; 3; 6 y δu = 80 mm; límites de clase un micrómetro antes de μ = 1, 2, 4.
        self.assertEqual(
            [c["delta_max_mm"] for c in plan], [5.0, 9.999, 15.0, 19.999, 30.0, 39.999, 60.0, 80.0]
        )
        self.assertEqual(plan[0]["nombre"], "ciclo_0005.000mm")
        for c in plan:
            self.assertEqual(cal.clase_por_ductilidad(c["delta_max_mm"] / 1000.0, self.IDEAL), c["clase_objetivo"])

    def test_plan_con_delta_u_por_0_8_vmax(self):
        # δu = 0,0623456 m por 0,8 Vmax: el ciclo de la clase V va al micrómetro siguiente (62,346 mm), dentro de V.
        ideal = {"delta_y_m": 0.01, "delta_u_m": 0.0623456, "mu_u": 6.23456, "criterio_delta_u": "0,8 Vmax"}
        plan = cal.plan_de_ciclos(ideal)
        (v,) = [c for c in plan if c["clase_objetivo"] == "V"]
        self.assertEqual(v["delta_max_mm"], 62.346)
        self.assertEqual(cal.clase_por_ductilidad(v["delta_max_mm"] / 1000.0, ideal), "V")
        # IV en el punto medio de μ ∈ (4; 6,23456]: μ = 5,11728, δ = 51,173 mm.
        (iv,) = [c for c in plan if c["clase_objetivo"] == "IV"]
        self.assertEqual(iv["delta_max_mm"], 51.173)


class TestEtaFormaCerrada(unittest.TestCase):
    """eta de una envolvente elastoplástica perfecta con descarga lineal.

    Deducción (a mano). Envolvente: V = k δ para δ <= δy y V = Fy para
    δy <= δ <= δu, con δy = Fy/k.
      Et = ∫₀^δu V dδ = Fy δy/2 + Fy (δu - δy) = Fy (δu - δy/2).
    Ciclo hasta δmax >= δy y descarga lineal de rigidez k' hasta V = 0, en
    δ0 = δmax - Fy/k':
      energía de carga ∫₀^δmax V dδ = Fy (δmax - δy/2);
      energía devuelta en la descarga = Fy²/(2 k');
      Ed = Fy (δmax - δy/2) - Fy²/(2 k').
    Con k' = k, Fy²/(2k) = Fy δy/2, luego Ed = Fy (δmax - δy) y
      η = 1 - Ed/Et = 1 - (δmax - δy)/(δu - δy/2) = 1 - (μ - 1)/(μu - 1/2),
    con μ = δmax/δy y μu = δu/δy. En la rama elástica (δmax <= δy) la descarga
    vuelve por la misma recta: Ed = k δmax²/2 - (k δmax)²/(2k) = 0 y η = 1.
    Con k' = k/2: Fy²/(2k') = Fy δy, Ed = Fy (δmax - 3δy/2) y
      η = 1 - (δmax - 1,5 δy)/(δu - δy/2).
    Ejemplo: k = 10 000 kN/m, Fy = 100 kN (δy = 0,01 m), δu = 0,06 m:
    Et = 100·(0,06 - 0,005) = 5,5 kJ; con δmax = 0,035 m y k' = k,
    Ed = 100·0,025 = 2,5 kJ y η = 1 - 2,5/5,5 = 6/11.
    """

    K = 10000.0
    FY = 100.0
    DY = 0.01
    DU = 0.06

    def envolvente(self):
        # δ = i/2000 m (0,5 mm): δy = 0,01 m cae en la malla, así el trapecio es exacto.
        delta = [i / 2000 for i in range(0, 121)]
        return delta, [min(self.K * d, self.FY) for d in delta]

    def ciclo(self, d_max: float, k_desc: float):
        env_d, env_v = self.envolvente()
        carga = [(d, v) for d, v in zip(env_d, env_v) if d <= d_max + 1e-15]
        v_rev = carga[-1][1]
        descarga = []
        j = 1
        while True:
            # Paso de 0,7 mm: el corte con V = 0 cae entre muestras y se interpola.
            d = d_max - 0.0007 * j
            v = v_rev - k_desc * (d_max - d)
            descarga.append((d, v))
            if v < -20.0:
                break
            j += 1
        puntos = carga + descarga
        return [p[0] for p in puntos], [p[1] for p in puntos]

    def eta_cerrada(self, d_max: float, k_desc: float) -> float:
        if d_max <= self.DY:
            return 1.0
        ed = self.FY * (d_max - self.DY / 2.0) - self.FY**2 / (2.0 * k_desc)
        return 1.0 - ed / (self.FY * (self.DU - self.DY / 2.0))

    def test_ejemplo_numerico(self):
        self.assertAlmostEqual(self.eta_cerrada(0.035, self.K), 6.0 / 11.0, places=12)
        # Forma en ductilidades: 1 - (μ - 1)/(μu - 1/2) con μ = 3,5 y μu = 6.
        self.assertAlmostEqual(self.eta_cerrada(0.035, self.K), 1.0 - 2.5 / 5.5, places=12)

    def test_eta_desde_ciclo_igual_a_la_formula(self):
        env = self.envolvente()
        for d_max in (0.005, 0.01, 0.02, 0.035, 0.06):
            for k_desc in (self.K, self.K / 2.0):
                with self.subTest(d_max=d_max, k=k_desc):
                    r = cal.eta_desde_ciclo(env, self.ciclo(d_max, k_desc), self.DU)
                    v_rev = min(self.K * d_max, self.FY)
                    self.assertAlmostEqual(r["et_kj"], 5.5, places=9)
                    self.assertTrue(r["corte_fuerza_nula"])
                    self.assertAlmostEqual(r["delta_residual_m"], d_max - v_rev / k_desc, places=12)
                    self.assertAlmostEqual(r["k_descarga_kn_m"], k_desc, places=6)
                    if d_max <= self.DY and k_desc == self.K:
                        self.assertAlmostEqual(r["eta"], 1.0, places=9)
                    elif d_max > self.DY:
                        self.assertAlmostEqual(r["eta"], self.eta_cerrada(d_max, k_desc), places=9)

    def test_eta_lineal_igual_a_la_formula(self):
        env = self.envolvente()
        for d_max in (0.005, 0.02, 0.035, 0.06):
            for k_desc in (self.K, self.K / 2.0):
                if d_max <= self.DY and k_desc != self.K:
                    continue
                with self.subTest(d_max=d_max, k=k_desc):
                    self.assertAlmostEqual(
                        cal.eta_lineal(env, d_max, self.DU, k_desc), self.eta_cerrada(d_max, k_desc), places=9
                    )
        with self.assertRaises(ValueError):
            cal.eta_lineal(env, 0.02, self.DU, 0.0)


class TestProtocolo(unittest.TestCase):
    def test_ciclo_con_pasos_de_un_milimetro_o_menos(self):
        for d_max, n in ((2.638, 20), (162.304, 163), (200.0, 200)):
            with self.subTest(d_max=d_max):
                p = cal.protocolo_ciclo(d_max)
                self.assertEqual(len(p), 2 * n + 1)
                self.assertEqual(p[0], 0.0)
                self.assertEqual(p[n], d_max)
                self.assertEqual(p[-1], 0.0)
                pasos = [abs(b - a) for a, b in zip(p, p[1:])]
                self.assertLessEqual(max(pasos), 1.0 + 1e-12)
                self.assertAlmostEqual(min(pasos), d_max / n, places=9)
        with self.assertRaises(ValueError):
            cal.protocolo_ciclo(0.0)

    def test_pasos_de_la_monotonica(self):
        # Pasos de 0,5 mm o menores, con 200 como mínimo: 200 mm -> 400, 300 mm -> 600, 600 mm -> 1200, 50 mm -> 200.
        self.assertEqual([cal.pasos_monotonica_hasta(a) for a in (200.0, 300.0, 600.0, 50.0)], [400, 600, 1200, 200])
        self.assertEqual(cal.pasos_monotonica(cal.ESPECIMENES["thesis"]), 400)
        self.assertEqual(cal.pasos_monotonica(cal.ESPECIMENES["tana90u7"]), 600)

    def test_ejecutable_inexistente(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(cal.ErrorCalibracion):
                cal.correr_fall_n(Path(tmp) / "no_existe.exe", "thesis", Path(tmp) / "s", "monotonic", tip_mm=1.0, pasos=1)


@unittest.skipUnless(
    (FUENTES_MOTOR / "ReducedRCColumnSpecimenPresets.hh").is_file()
    and (FUENTES_MOTOR / "ReducedRCColumnReferenceSpec.hh").is_file(),
    "fuentes del motor fall_n no disponibles",
)
class TestEspecimenesSegunElCodigoDelMotor(unittest.TestCase):
    """Los datos de ``ESPECIMENES`` deben ser los del código C++ del motor (no inventados)."""

    CAMPOS = {
        "column_height_m": "altura_m",
        "section_b_m": "b_m",
        "section_h_m": "h_m",
        "cover_m": "recubrimiento_m",
        "longitudinal_bar_diameter_m": "diametro_barra_m",
        "longitudinal_bar_count": "barras_longitudinales",
        "tie_spacing_m": "separacion_estribos_m",
        "concrete_fpc_mpa": "fpc_mpa",
        "steel_fy_mpa": "fy_mpa",
        "tie_fy_mpa": "fyh_mpa",
        "rho_s": "rho_s",
        "steel_E_mpa": "es_mpa",
        "steel_b": "b_endurecimiento",
    }

    def test_geometria_materiales_y_carga_axial(self):
        spec = (FUENTES_MOTOR / "ReducedRCColumnReferenceSpec.hh").read_text(encoding="utf-8")
        base = {m.group(1): float(m.group(2)) for m in re.finditer(r"(?:double|int)\s+(\w+)\{([-+0-9.eE]+)\};", spec)}
        texto = (FUENTES_MOTOR / "ReducedRCColumnSpecimenPresets.hh").read_text(encoding="utf-8")
        inicio = texto.index("make_reduced_rc_column_reference_spec(ReducedRCColumnSpecimenPreset preset)")
        fin = texto.index("default_axial_compression_mn(")
        cambios = {
            m.group(1): {k: float(v) for k, v in re.findall(r"spec\.(\w+)\s*=\s*([-+0-9.eE]+);", m.group(2))}
            for m in re.finditer(r"case ReducedRCColumnSpecimenPreset::(\w+):(.*?)return spec;", texto[inicio:fin], re.S)
        }
        axial = {
            k: float(v)
            for k, v in re.findall(r"case ReducedRCColumnSpecimenPreset::(\w+):\s*return\s*([-+0-9.eE]+);", texto[fin:])
        }
        self.assertEqual(set(cambios), {e.preset for e in cal.ESPECIMENES.values()})
        for esp in cal.ESPECIMENES.values():
            valores = dict(base)
            valores.update(cambios[esp.preset])
            for campo_cpp, campo in self.CAMPOS.items():
                self.assertAlmostEqual(getattr(esp, campo), valores[campo_cpp], places=12, msg=(esp.clave, campo))
            self.assertAlmostEqual(esp.carga_axial_mn, axial[esp.preset], places=12, msg=esp.clave)


class TestCriterioDeDeltaU(unittest.TestCase):
    """Fuentes de δu: límite declarado solo para la columna de referencia; ensayos, solo 0,8 Vmax."""

    def test_limite_declarado_solo_en_la_columna_de_referencia(self):
        for clave, esp in cal.ESPECIMENES.items():
            with self.subTest(clave=clave):
                if clave == "thesis":
                    self.assertEqual((esp.delta_limite_mm, esp.alcance_mm), (200.0, 200.0))
                    self.assertEqual(esp.descripcion, "Columna de referencia interna del motor")
                    self.assertIn("doc/ch88_validation_reboot_master_plan.tex", esp.fuente_limite)
                    self.assertIn("dd07d5f", esp.fuente_limite)
                    self.assertEqual(esp.referencia, "")
                else:
                    self.assertIsNone(esp.delta_limite_mm)
                    self.assertIsNone(esp.deriva_limite)
                    self.assertEqual(esp.fuente_limite, "")
                    self.assertGreaterEqual(esp.alcance_mm, 300.0)
                    self.assertTrue(esp.referencia)

    def test_calibrados_y_retirados(self):
        self.assertEqual(cal.CALIBRADOS, OBLIGATORIOS)
        self.assertEqual(set(cal.RETIRADOS), {"tana90u6", "saatu6"})
        self.assertEqual(set(cal.CALIBRADOS) | set(cal.RETIRADOS), set(cal.ESPECIMENES))
        self.assertFalse(set(cal.CALIBRADOS) & set(cal.RETIRADOS))
        self.assertEqual(set(CALIBRADOS), set(cal.CALIBRADOS))
        self.assertEqual(pipeline.TABLAS_FALLN_COMPARACION, tuple(f"eta_falln_{c}" for c in cal.CALIBRADOS))
        for clave, registros in cal.RETIRADOS.items():
            with self.subTest(clave=clave):
                # Sin salidas: ni corridas guardadas ni tabla derivada.
                self.assertFalse((DIR_FALLN / clave).exists())
                self.assertEqual(sorted(DIR_DERIVADAS.glob(f"eta_falln_{clave}.*")), [])
                self.assertEqual([r["alcance_mm"] for r in registros], [cal.ALCANCE_ENSAYOS_MM, cal.ALCANCE_COMPROBACION_RETIRO_MM])
                for r in registros:
                    # El máximo está en el último punto y ninguna caída respecto de un máximo previo llega al 20 %.
                    self.assertEqual(r["delta_v_max_mm"], r["alcance_mm"])
                    self.assertGreater(r["menor_fraccion_maximo_previo"], cal.FRACCION_ULTIMA)
                motivo = cal.motivo_retiro(clave)
                self.assertIn("no baja a 0,8 Vmax", motivo)
                self.assertIn("hasta 300 mm", motivo)
                self.assertIn("hasta 600 mm", motivo)
                self.assertIn("no tiene tabla derivada", motivo)

    @unittest.skipUnless(DOC_PLAN.is_file(), "documentación del motor fall_n no disponible")
    def test_limite_de_200_mm_en_la_documentacion_publica(self):
        # Cada frase citada en FUENTE_LIMITE_REFERENCIA está en las líneas de doc/ch88 que se citan, y esas líneas
        # hablan del benchmark estructural reducido (no del modelo local XFEM, al que se refieren las frases de la
        # envolvente de diseño de 200 mm de doc/ch95 y doc/ch89).
        lineas = DOC_PLAN.read_text(encoding="utf-8").splitlines()

        def tramo(primera: int, ultima: int) -> str:
            return sin_marcas_latex(" ".join(lineas[primera - 1:ultima]))

        parrafo, pie, etiqueta = tramo(2813, 2818), tramo(2892, 2894), tramo(2895, 2895)
        self.assertIn(
            "on the reduced structural benchmark itself through scripts/run_reduced_rc_internal_hysteresis_200mm.py",
            parrafo,
        )
        self.assertIn("the declared internal slice reaches the full 50,100,150,200 mm cyclic protocol", parrafo)
        self.assertNotIn("xfem", parrafo.lower())
        self.assertIn("Internal fall_n hysteresis bundle frozen up to 200 mm", pie)
        self.assertEqual(etiqueta, r"\label{fig:validation-reboot-internal-hysteresis-200mm}")
        fuente = cal.FUENTE_LIMITE_REFERENCIA
        citas = re.findall(r"«([^»]*)»", fuente)
        self.assertEqual(len(citas), 2)
        self.assertIn(citas[0], parrafo)
        self.assertIn(citas[1], pie)
        for referencia in ("doc/ch88_validation_reboot_master_plan.tex", "revisión dd07d5f", "l. 2813-2818",
                           "l. 2892-2894", "fig:validation-reboot-internal-hysteresis-200mm",
                           "doc/figures/validation_reboot/internal_hysteresis_200mm_summary.json",
                           "no es un límite de deriva ni de capacidad de la columna"):
            self.assertIn(referencia, fuente)
        for ajena in ("ch95", "ch89", "design envelope", "design_envelope", "diagnostic", "XFEM", "300 mm"):
            self.assertNotIn(ajena, fuente)

    @unittest.skipUnless(GUION_200.is_file() and MAIN_BENCHMARK.is_file(), "código del motor fall_n no disponible")
    def test_la_corrida_documentada_usa_el_ejecutable_y_la_columna_del_prototipo(self):
        # El guion que cita doc/ch88 corre el mismo ejecutable que el prototipo, sin --specimen; sin esa opción el
        # ejecutable usa la columna de referencia (valor por defecto «thesis», preset thesis_reference).
        guion = GUION_200.read_text(encoding="utf-8")
        self.assertIn('"fall_n_reduced_rc_column_reference_benchmark.exe"', guion)
        self.assertEqual(cal.EJECUTABLE_POR_DEFECTO.name, "fall_n_reduced_rc_column_reference_benchmark.exe")
        self.assertIn('parser.add_argument("--amplitudes-mm", default="50,100,150,200")', guion)
        self.assertNotIn("--specimen", guion)
        principal = MAIN_BENCHMARK.read_text(encoding="utf-8")
        self.assertIn('std::string specimen{"thesis"};', principal)
        self.assertEqual(cal.ESPECIMENES["thesis"].preset, "thesis_reference")

    @unittest.skipUnless(DOC_CORRIDA_200.is_file(), "documentación del motor fall_n no disponible")
    def test_corrida_documentada_de_la_columna_de_referencia(self):
        datos = json.loads(DOC_CORRIDA_200.read_text(encoding="utf-8"))
        orden = datos["command"]
        self.assertTrue(orden[0].endswith("fall_n_reduced_rc_column_reference_benchmark.exe"))
        self.assertNotIn("--specimen", orden)  # espécimen por defecto del ejecutable: la columna de referencia
        self.assertEqual(orden[orden.index("--axial-compression-mn") + 1], "0.02")
        self.assertEqual(float(orden[orden.index("--axial-compression-mn") + 1]), cal.ESPECIMENES["thesis"].carga_axial_mn)
        self.assertEqual(orden[orden.index("--amplitudes-mm") + 1], "50,100,150,200")
        self.assertEqual((datos["status"], datos["max_abs_tip_drift_mm"]), ("completed", 200.0))


class TestDatosFallNGuardados(unittest.TestCase):
    """Corridas de fall_n guardadas en care/calibracion/fall_n y tablas derivadas."""

    def test_especimenes_obligatorios_calibrados(self):
        for clave in OBLIGATORIOS:
            self.assertIn(clave, CALIBRADOS)
            self.assertTrue((DIR_DERIVADAS / f"eta_falln_{clave}.csv").is_file(), clave)
            self.assertTrue((DIR_DERIVADAS / f"eta_falln_{clave}.json").is_file(), clave)
        self.assertEqual(
            sorted(p.name for p in DIR_DERIVADAS.iterdir()),
            sorted(f"eta_falln_{c}.{ext}" for c in CALIBRADOS for ext in ("csv", "json")),
        )

    def test_armadura_y_seccion_segun_el_binario(self):
        # El manifiesto de cada corrida declara la armadura con la que el binario armó la sección.
        for clave in CALIBRADOS:
            esp = cal.ESPECIMENES[clave]
            man = json.loads((DIR_FALLN / clave / "monotonica" / "runtime_manifest.json").read_text(encoding="utf-8"))
            armadura = man["reinforcement_area"]
            self.assertEqual(armadura["bar_count"], esp.barras_longitudinales, clave)
            self.assertAlmostEqual(armadura["single_bar_area_m2"], math.pi * esp.diametro_barra_m**2 / 4.0, places=12)
            self.assertAlmostEqual(armadura["gross_section_area_m2"], esp.b_m * esp.h_m, places=12)

    def test_solo_los_archivos_indicados(self):
        for clave in CALIBRADOS:
            dir_esp = DIR_FALLN / clave
            self.assertTrue((dir_esp / cal.NOMBRE_MONOTONICA).is_dir(), clave)
            ciclos = [p for p in dir_esp.iterdir() if p.name.startswith(cal.PREFIJO_CICLO)]
            self.assertGreaterEqual(len(ciclos), 4, clave)
            self.assertEqual(sorted(p.name for p in dir_esp.iterdir()), sorted([cal.NOMBRE_MONOTONICA] + [p.name for p in ciclos]))
            for corrida in [dir_esp / cal.NOMBRE_MONOTONICA] + ciclos:
                self.assertEqual(
                    sorted(p.name for p in corrida.iterdir()),
                    sorted(["comparison_hysteresis.csv", "comparison_protocol.csv", "runtime_manifest.json"]),
                    corrida,
                )

    def test_eta_en_rango_y_no_creciente_con_dmax(self):
        for clave in CALIBRADOS:
            ciclos = cal.evaluar_corridas(clave)["ciclos"]
            d_max = [r["delta_max_m"] for r in ciclos]
            etas = [r["eta"] for r in ciclos]
            self.assertEqual(d_max, sorted(d_max))
            for r in ciclos:
                self.assertGreaterEqual(r["eta_sin_recortar"], 0.0, r["nombre"])
                self.assertLessEqual(r["eta_sin_recortar"], 1.0, r["nombre"])
                self.assertTrue(r["corte_fuerza_nula"], r["nombre"])
            for a, b in zip(etas, etas[1:]):
                self.assertLessEqual(b, a + 1e-12, clave)

    def test_protocolos_guardados(self):
        for clave in CALIBRADOS:
            for corrida in (DIR_FALLN / clave).iterdir():
                if not corrida.name.startswith(cal.PREFIJO_CICLO):
                    continue
                with (corrida / "comparison_protocol.csv").open(encoding="utf-8") as fh:
                    objetivo = [float(f["target_drift_m"]) * 1000.0 for f in csv.DictReader(fh)]
                d_max = float(corrida.name[len(cal.PREFIJO_CICLO):-2])
                i = objetivo.index(max(objetivo))
                self.assertAlmostEqual(objetivo[i], d_max, places=6)
                self.assertEqual(objetivo[0], 0.0)
                self.assertAlmostEqual(objetivo[-1], 0.0, places=9)
                pasos = [b - a for a, b in zip(objetivo, objetivo[1:])]
                self.assertLessEqual(max(abs(p) for p in pasos), 1.0 + 1e-6, corrida)
                self.assertTrue(all(p > 0 for p in pasos[:i]) and all(p < 0 for p in pasos[i:]), corrida)

    def test_rama_de_carga_sigue_la_envolvente(self):
        for clave in CALIBRADOS:
            ev = cal.evaluar_corridas(clave)
            env_d, env_v = ev["envolvente"]
            v_max = ev["idealizacion"]["v_max_kn"]
            for r in ev["ciclos"]:
                d, v = cal.leer_curva(ev["directorio"] / r["nombre"] / "comparison_hysteresis.csv")
                i = d.index(max(d))
                for k in range(i + 1):
                    # Interpolación lineal independiente de la del módulo.
                    j = next(j for j in range(1, len(env_d)) if d[k] <= env_d[j])
                    t = (d[k] - env_d[j - 1]) / (env_d[j] - env_d[j - 1])
                    v_env = env_v[j - 1] + t * (env_v[j] - env_v[j - 1])
                    self.assertLess(abs(v[k] - v_env), 0.01 * v_max, (clave, r["nombre"], k))

    def test_monotonica_y_manifiestos(self):
        for clave in CALIBRADOS:
            esp = cal.ESPECIMENES[clave]
            traza = traza_de(clave)
            delta, _ = cal.leer_curva(DIR_FALLN / clave / "monotonica" / "comparison_hysteresis.csv")
            # La envolvente llega al alcance con pasos iguales de 0,5 mm o menores.
            self.assertAlmostEqual(delta[-1], esp.alcance_mm / 1000.0, places=12)
            pasos = [b - a for a, b in zip(delta, delta[1:])]
            self.assertLessEqual(max(pasos), cal.PASO_MAXIMO_MONOTONICA_MM / 1000.0 * (1.0 + 1e-6), clave)
            self.assertEqual(len(delta), cal.pasos_monotonica(esp) + 1, clave)
            for corrida in (DIR_FALLN / clave).iterdir():
                man = json.loads((corrida / "runtime_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(man["status"], "completed", corrida)
                self.assertEqual(man["build"], traza["motor"]["build"], corrida)
                self.assertEqual(man["beam_integration"], "lobatto", corrida)
                self.assertEqual(man["beam_nodes"], 4, corrida)
                self.assertAlmostEqual(man["axial_compression_mn"], esp.carga_axial_mn, places=12)
                self.assertEqual(man["analysis"], "monotonic" if corrida.name == "monotonica" else "cyclic")
            self.assertTrue(traza["motor"]["revision"].startswith("dd07d5f"))

    def test_delta_u_independiente(self):
        criterios = {}
        for clave in CALIBRADOS:
            with self.subTest(clave=clave):
                esp = cal.ESPECIMENES[clave]
                d, v = curva_csv(DIR_FALLN / clave / "monotonica" / "comparison_hysteresis.csv")
                du = delta_u_a_mano(d, v)
                ideal = traza_de(clave)["idealizacion"]
                if du is None:
                    # Sin degradación solo vale el límite declarado (la corrida termina en él).
                    self.assertIsNotNone(esp.delta_limite_mm)
                    self.assertAlmostEqual(d[-1], esp.delta_limite_mm / 1000.0, places=12)
                    du, criterio = esp.delta_limite_mm / 1000.0, "limite declarado"
                else:
                    criterio = "0,8 Vmax"
                    self.assertLess(du, d[-1])
                self.assertEqual(ideal["criterio_delta_u"], criterio)
                self.assertAlmostEqual(ideal["delta_u_m"], du, places=12)
                self.assertAlmostEqual(cal.evaluar_corridas(clave)["idealizacion"]["delta_u_m"], du, places=12)
                criterios[clave] = criterio
        # La columna de referencia no baja a 0,8 Vmax antes de 200 mm; tana90u7 sí, después del pico.
        self.assertEqual(criterios.get("thesis"), "limite declarado")
        self.assertEqual(criterios.get("tana90u7"), "0,8 Vmax")

    def test_tabla_y_trazabilidad_reproducibles(self):
        for clave in CALIBRADOS:
            with self.subTest(clave=clave), tempfile.TemporaryDirectory() as tmp:
                nueva = cal.calibrar(clave, correr=False, dir_derivadas=Path(tmp))
                guardada = traza_de(clave)
                csv_nuevo = (Path(tmp) / f"eta_falln_{clave}.csv").read_text(encoding="utf-8")
                csv_guardado = (DIR_DERIVADAS / f"eta_falln_{clave}.csv").read_text(encoding="utf-8")
                self.assertEqual(csv_nuevo, csv_guardado)
                self.assertEqual(nueva["eta_por_clase"], guardada["eta_por_clase"])
                self.assertEqual(nueva["notas"], guardada["notas"])
                self.assertEqual(nueva["criterio_delta_u"], guardada["criterio_delta_u"])
                self.assertEqual(
                    [c["sha256"] for c in nueva["corridas"]], [c["sha256"] for c in guardada["corridas"]]
                )

    def test_tabla_por_clase_desde_los_ciclos_representativos(self):
        for clave in CALIBRADOS:
            traza = traza_de(clave)
            ideal = traza["idealizacion"]
            rep = {c["clase_objetivo"]: c for c in traza["corridas"] if c["papel"] == "representativa"}
            for c in rep.values():
                self.assertEqual(cal.clase_por_ductilidad(c["delta_max_m"], ideal), c["clase_objetivo"])
            self.assertEqual(traza["eta_por_clase"]["0"], 1.0)
            for i, clase in enumerate(CLASES[1:]):
                if clase == "V":
                    # Convención de la JBDPA: la clase V vale 0 (colapso) para que R = 0 dé la banda «colapso».
                    self.assertEqual(traza["eta_por_clase"]["V"], 0.0, clave)
                    continue
                # Clase vacía antes de δu: el factor del ciclo de la siguiente clase con ciclo (lado seguro).
                fuente = clase if clase in rep else next(c for c in CLASES[i + 2:] if c in rep)
                esperado = math.floor(rep[fuente]["eta"] * 1000.0 + 1e-9) / 1000.0
                self.assertEqual(traza["eta_por_clase"][clase], esperado, (clave, clase))

    def test_comparacion_con_la_jbdpa(self):
        jbdpa = {"0": 1.0, "I": 0.95, "II": 0.75, "III": 0.50, "IV": 0.10, "V": 0.0}
        self.assertEqual(cargar_tablas().eta["columna_ductil"], jbdpa)
        for clave in CALIBRADOS:
            traza = traza_de(clave)
            comp = traza["comparacion_jbdpa"]
            self.assertEqual(comp["eta_jbdpa"], jbdpa)
            for clase in CLASES:
                self.assertAlmostEqual(
                    comp["diferencia"][clase], traza["eta_por_clase"][clase] - jbdpa[clase], places=12
                )
            self.assertEqual(traza["aviso"], AVISO_LABORATORIO)
            esp = cal.ESPECIMENES[clave]
            self.assertEqual(traza["especimen"]["altura_m"], esp.altura_m)
            self.assertEqual(traza["especimen"]["alcance_mm"], esp.alcance_mm)
            self.assertEqual(traza["especimen"]["delta_limite_mm"], esp.delta_limite_mm)

    def test_trazabilidad_del_criterio_y_de_las_opciones(self):
        for clave in CALIBRADOS:
            with self.subTest(clave=clave):
                traza = traza_de(clave)
                esp = cal.ESPECIMENES[clave]
                criterio = traza["criterio_delta_u"]
                self.assertEqual(criterio["aplicado"], traza["idealizacion"]["criterio_delta_u"])
                self.assertEqual(criterio["delta_u_m"], traza["idealizacion"]["delta_u_m"])
                self.assertEqual((criterio["alcance_corrida_mm"], criterio["limite_declarado_mm"]),
                                 (esp.alcance_mm, esp.delta_limite_mm))
                self.assertEqual(criterio["retirados"], {c: cal.motivo_retiro(c) for c in cal.RETIRADOS})
                self.assertNotIn("validacion", traza["especimen"])
                self.assertEqual(traza["motor"]["fuente_opciones"], cal.FUENTE_OPCIONES)
                self.assertIn("Elección declarada del prototipo", traza["motor"]["fuente_opciones"])
                self.assertEqual(traza["motor"]["opciones_elemento"], list(cal.OPCIONES_ELEMENTO))
                monotonica = traza["corridas"][0]
                self.assertEqual(monotonica["papel"], "envolvente")
                self.assertEqual(monotonica["argumentos"][monotonica["argumentos"].index("--monotonic-tip-mm") + 1],
                                 repr(esp.alcance_mm))
                self.assertLessEqual(monotonica["paso_mm"], cal.PASO_MAXIMO_MONOTONICA_MM)
                if esp.referencia:
                    self.assertTrue(any(esp.referencia in n and "no usa datos del ensayo" in n for n in traza["notas"]))


class TestTablaDerivadaEnCargarTablas(unittest.TestCase):
    def test_cargar_tablas_acepta_la_tabla_derivada(self):
        base = cargar_tablas()
        self.assertEqual(base.version, "v0-lab")
        for clave in CALIBRADOS:
            ruta = DIR_DERIVADAS / f"eta_falln_{clave}.csv"
            with ruta.open(encoding="utf-8", newline="") as fh:
                filas = list(csv.DictReader(fh))
            self.assertEqual(len(filas), 1)
            self.assertEqual(filas[0]["tipo"], "columna_ductil")
            self.assertEqual(filas[0]["tabla_propia"], "no")
            t = cargar_tablas(eta_alterna=ruta)
            self.assertEqual(t.version, f"v0-lab+eta_falln_{clave}")
            self.assertEqual(t.eta["columna_ductil"], {c: float(filas[0][f"clase_{c}"]) for c in CLASES})
            self.assertFalse(t.tabla_propia["columna_ductil"])
            self.assertEqual(t.peso_q["columna_ductil"], 1.0)
            self.assertEqual(t.eta["columna_fragil"], base.eta["columna_fragil"])
            self.assertIn(ruta.name, t.notas[0])


def _build_guardado() -> str | None:
    ruta = DIR_DERIVADAS / "eta_falln_tana90u7.json"
    return json.loads(ruta.read_text(encoding="utf-8"))["motor"]["build"] if ruta.is_file() else None


@unittest.skipUnless(exe_disponible(), "ejecutable de fall_n no disponible")
class TestCorridaRealCorta(unittest.TestCase):
    """Corre el binario de fall_n y exige que sea el build de las corridas guardadas (si no, se salta con el motivo)."""

    @classmethod
    def setUpClass(cls):
        clave = "tana90u7"
        if not (DIR_DERIVADAS / f"eta_falln_{clave}.json").is_file():
            raise unittest.SkipTest(f"no está la trazabilidad de {clave}")
        traza = traza_de(clave)
        (fila,) = [c for c in traza["corridas"] if c["papel"] == "representativa" and c["clase_objetivo"] == "III"]
        guardada = DIR_FALLN / clave / fila["nombre"]
        if not guardada.is_dir():
            raise unittest.SkipTest(f"no está la corrida guardada {guardada}")
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            cls.salida = cal.correr_fall_n(cal.ejecutable_por_defecto(), clave, Path(cls._tmp.name) / "ciclo", "cyclic",
                                           protocolo_mm=cal.protocolo_ciclo(fila["protocolo"]["delta_max_mm"]),
                                           tiempo_max_s=120.0)
        except (cal.ErrorCalibracion, OSError) as exc:
            cls._tmp.cleanup()
            raise unittest.SkipTest(f"el ejecutable no completa una corrida corta de fall_n: {str(exc)[:200]}")
        build = json.loads((cls.salida / "runtime_manifest.json").read_text(encoding="utf-8")).get("build")
        if build != traza["motor"]["build"]:
            cls._tmp.cleanup()
            raise unittest.SkipTest(
                f"el ejecutable es el build {build!r} y las corridas guardadas son del build {traza['motor']['build']!r}"
            )
        cls.guardada = guardada

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_reproduce_byte_a_byte_una_corrida_guardada(self):
        for archivo in ("comparison_hysteresis.csv", "comparison_protocol.csv"):
            with self.subTest(archivo=archivo):
                self.assertEqual((self.salida / archivo).read_bytes(), (self.guardada / archivo).read_bytes())

    def test_reproduce_como_texto_el_primer_paso_de_cada_envolvente(self):
        # Corrida de un paso hasta el primer desplazamiento de cada envolvente guardada: drift_m y base_shear_MN de
        # ese paso salen con el mismo texto (la afirmación de FUENTE_OPCIONES). p no se compara: es la fracción de
        # la historia (paso/número de pasos), 1 en la corrida de un paso y 1/n en la guardada de n pasos.
        for clave in CALIBRADOS:
            with self.subTest(clave=clave), tempfile.TemporaryDirectory() as tmp:
                guardada = filas_csv(DIR_FALLN / clave / "monotonica" / "comparison_hysteresis.csv")
                salida = cal.correr_fall_n(
                    cal.ejecutable_por_defecto(), clave, Path(tmp) / "corta", "monotonic",
                    tip_mm=float(guardada[1]["drift_m"]) * 1000.0, pasos=1, tiempo_max_s=120.0,
                )
                self.assertEqual(
                    sorted(p.name for p in salida.iterdir()),
                    sorted(["comparison_hysteresis.csv", "comparison_protocol.csv", "runtime_manifest.json"]),
                )
                nueva = filas_csv(salida / "comparison_hysteresis.csv")
                self.assertEqual(len(nueva), 2)
                campos = ("step", "drift_m", "base_shear_MN")
                self.assertEqual([nueva[1][c] for c in campos], [guardada[1][c] for c in campos])
                self.assertEqual(float(nueva[1]["p"]), 1.0)
                self.assertAlmostEqual(float(guardada[1]["p"]), 1.0 / (len(guardada) - 1), places=10)


@unittest.skipUnless(exe_disponible(), "ejecutable de fall_n no disponible")
class TestPasoDeLaMonotonica(unittest.TestCase):
    """δu de tana90u7 con pasos de 1 mm frente a la corrida guardada (0,5 mm): la afirmación de ``FUENTE_OPCIONES``."""

    def test_delta_u_de_tana90u7_con_pasos_de_1_mm(self):
        if _build_guardado() is None:
            self.skipTest("no está la trazabilidad de tana90u7")
        esp = cal.ESPECIMENES["tana90u7"]
        with tempfile.TemporaryDirectory() as tmp:
            salida = cal.correr_fall_n(cal.ejecutable_por_defecto(), esp.clave, Path(tmp) / "m", "monotonic",
                                       tip_mm=esp.alcance_mm, pasos=round(esp.alcance_mm), tiempo_max_s=300.0)
            build = json.loads((salida / "runtime_manifest.json").read_text(encoding="utf-8"))["build"]
            if build != _build_guardado():
                self.skipTest(f"el ejecutable es el build {build!r}, no el de las corridas guardadas")
            d, v = curva_csv(salida / "comparison_hysteresis.csv")
        self.assertAlmostEqual(max(b - a for a, b in zip(d, d[1:])), 0.001, places=12)
        du_1mm = delta_u_a_mano(d, v)
        self.assertIsNotNone(du_1mm)
        du_guardado = traza_de("tana90u7")["idealizacion"]["delta_u_m"]
        self.assertLess(abs(du_1mm - du_guardado), 0.25e-3)


@unittest.skipUnless(exe_disponible(), "ejecutable de fall_n no disponible")
class TestRetiradosConElBinario(unittest.TestCase):
    """Repite la corrida prolongada de cada espécimen retirado y comprueba, a mano, lo que dice ``RETIRADOS``."""

    def test_sin_degradacion_hasta_600_mm(self):
        if _build_guardado() is None:
            self.skipTest("no está la trazabilidad de tana90u7 (build de referencia)")
        for clave, registros in cal.RETIRADOS.items():
            with self.subTest(clave=clave):
                r = cal.comprobar_degradacion(clave, max(c["alcance_mm"] for c in registros))
                if r["build"] != _build_guardado():
                    self.skipTest(f"el ejecutable es el build {r['build']!r}, no el de las corridas guardadas")
                d, v = r["envolvente"]
                self.assertEqual(r["idealizacion"]["criterio_delta_u"], "fin de la curva")
                for registro in registros:
                    n = next(k for k in range(len(d)) if abs(d[k] - registro["alcance_mm"] / 1000.0) < 1e-9)
                    dd, vv = d[: n + 1], v[: n + 1]
                    self.assertLessEqual(max(b - a for a, b in zip(dd, dd[1:])), 0.0005 + 1e-12)
                    v_max = max(vv)
                    i = vv.index(v_max)
                    # Ningún punto posterior al pico baja a 0,8 Vmax.
                    self.assertFalse(any(x <= 0.8 * v_max for x in vv[i + 1:]), registro)
                    self.assertIsNone(delta_u_a_mano(dd, vv))
                    # Caída más honda respecto del máximo previo, a mano.
                    maximo, d_maximo, menor, d_menor, d_previo = 0.0, None, 1.0, None, None
                    for x, y in zip(dd, vv):
                        if y > maximo:
                            maximo, d_maximo = y, x
                        elif maximo > 0.0 and y / maximo < menor:
                            menor, d_menor, d_previo = y / maximo, x, d_maximo
                    self.assertGreater(menor, 0.8)
                    self.assertAlmostEqual(v_max, registro["v_max_kn"], delta=1.5e-3)
                    self.assertAlmostEqual(dd[i] * 1000.0, registro["delta_v_max_mm"], places=6)
                    self.assertAlmostEqual(menor, registro["menor_fraccion_maximo_previo"], delta=6e-5)
                    self.assertAlmostEqual(d_menor * 1000.0, registro["delta_menor_fraccion_mm"], places=6)
                    self.assertAlmostEqual(d_previo * 1000.0, registro["delta_maximo_previo_mm"], places=6)


class TestEtaIndependiente(unittest.TestCase):
    """η = 1 - Ed/Et de un ciclo guardado, calculado aquí con la curva leída a mano (sin las funciones del módulo)."""

    def test_ciclo_representativo_de_la_clase_iii_de_tana90u7(self):
        dir_u7 = DIR_FALLN / "tana90u7"
        if not dir_u7.is_dir():
            self.skipTest("no están las corridas guardadas de tana90u7")
        traza = traza_de("tana90u7")
        (nombre,) = [c["nombre"] for c in traza["corridas"] if c["papel"] == "representativa" and c["clase_objetivo"] == "III"]
        d, v = curva_csv(dir_u7 / nombre / "comparison_hysteresis.csv")
        i_max = d.index(max(d))
        carga = sum((d[k + 1] - d[k]) * (v[k + 1] + v[k]) / 2.0 for k in range(i_max))
        j = next(k for k in range(i_max + 1, len(v)) if v[k] <= 0.0)  # corte con fuerza nula en la descarga
        d0 = d[j - 1] + (0.0 - v[j - 1]) * (d[j] - d[j - 1]) / (v[j] - v[j - 1])
        descarga = sum((d[k] - d[k + 1]) * (v[k] + v[k + 1]) / 2.0 for k in range(i_max, j - 1))
        descarga += (d[j - 1] - d0) * v[j - 1] / 2.0
        ed = carga - descarga
        de, ve = curva_csv(dir_u7 / "monotonica" / "comparison_hysteresis.csv")
        self.assertAlmostEqual(de[-1], 0.300, places=9)  # la envolvente llega al alcance de 300 mm, más allá de δu
        # δu: primer punto posterior al pico con V <= 0,8 Vmax (lineal entre muestras); Et = ∫₀^δu de la envolvente.
        v_max = max(ve)
        i = ve.index(v_max)
        m = next(k for k in range(i + 1, len(ve)) if ve[k] <= 0.8 * v_max)
        du = de[m - 1] + (0.8 * v_max - ve[m - 1]) * (de[m] - de[m - 1]) / (ve[m] - ve[m - 1])
        et = sum((de[k + 1] - de[k]) * (ve[k + 1] + ve[k]) / 2.0 for k in range(m - 1))
        et += (du - de[m - 1]) * (ve[m - 1] + 0.8 * v_max) / 2.0
        ciclo = next(r for r in cal.evaluar_corridas("tana90u7")["ciclos"] if r["nombre"] == nombre)
        self.assertEqual(ciclo["clase"], "III")
        self.assertAlmostEqual(ciclo["ed_kj"], ed, places=9)
        self.assertAlmostEqual(ciclo["et_kj"], et, places=9)
        self.assertAlmostEqual(ciclo["eta_sin_recortar"], 1.0 - ed / et, places=9)
        self.assertAlmostEqual(traza["idealizacion"]["et_kj"], et, places=9)


class TestCoherenciaYSensibilidad(unittest.TestCase):
    def test_verificar_coherencia(self):
        parametros = cargar_tablas().parametros
        jbdpa = {"0": 1.0, "I": 0.95, "II": 0.75, "III": 0.50, "IV": 0.10, "V": 0.0}
        v = cal.verificar_coherencia(jbdpa, parametros)
        # Mitad de Q en clase III y el resto sin daño: R = 0,5 + 0,5·0,50 = 0,75 < 0,80.
        self.assertAlmostEqual(v["comprobaciones"][0]["r"], 0.75, places=12)
        self.assertTrue(v["cumple"])
        alta = dict(jbdpa, III=0.88)
        v = cal.verificar_coherencia(alta, parametros)
        self.assertAlmostEqual(v["comprobaciones"][0]["r"], 0.94, places=12)  # 0,5 + 0,5·0,88
        self.assertEqual([c["cumple"] for c in v["comprobaciones"]], [False, False, True, True])
        self.assertFalse(v["cumple"])

    def test_sensibilidad_delta_u(self):
        ideal = {"delta_u_m": 0.1, "et_kj": 10.0, "v_en_delta_u_kn": 20.0}
        ciclos = {"II": {"nombre": "ciclo_a", "ed_kj": 4.0, "eta": 0.6}}
        s = cal.sensibilidad_delta_u(ideal, ciclos, factor=1.5)
        # Et con 1,5·δu en meseta: 10 + 0,5·0,1·20 = 11 kJ; η = 1 - 4/11.
        self.assertAlmostEqual(s["et_alterno_kj"], 11.0, places=12)
        self.assertAlmostEqual(s["ciclos"][0]["eta_alterno"], 1.0 - 4.0 / 11.0, places=12)
        self.assertAlmostEqual(s["ciclos"][0]["diferencia"], 1.0 - 4.0 / 11.0 - 0.6, places=12)
        self.assertAlmostEqual(s["meseta_desde_m"], 0.1, places=12)

    def test_sensibilidad_con_la_envolvente_de_la_corrida(self):
        ideal = {"delta_u_m": 0.1, "et_kj": 6.875, "v_en_delta_u_kn": 75.0}
        ciclos = {"III": {"nombre": "ciclo_b", "ed_kj": 2.0, "eta": 1.0 - 2.0 / 6.875}}
        # Envolvente (0,0)-(0,05; 100)-(0,2; 25), pendiente -500 kN/m tras el pico: llega más allá de 1,5·δu = 0,15 m.
        # Et(0,15) = 0,5·0,05·100 + 0,1·(100 + 50)/2 = 2,5 + 7,5 = 10 kJ.
        larga = muestrear([(0.0, 0.0), (0.05, 100.0), (0.2, 25.0)], 1, 1000)
        s = cal.sensibilidad_delta_u(ideal, ciclos, factor=1.5, envolvente=larga)
        self.assertAlmostEqual(s["et_alterno_kj"], 10.0, places=12)
        self.assertIsNone(s["meseta_desde_m"])
        self.assertAlmostEqual(s["ciclos"][0]["eta_alterno"], 1.0 - 2.0 / 10.0, places=12)
        # Envolvente (0,0)-(0,05; 100)-(0,12; 65) que termina antes de 0,15 m: hasta 0,12 m y meseta a 65 kN.
        # Et = 2,5 + 0,07·(100 + 65)/2 + 0,03·65 = 2,5 + 5,775 + 1,95 = 10,225 kJ.
        corta = muestrear([(0.0, 0.0), (0.05, 100.0), (0.12, 65.0)], 1, 1000)
        s = cal.sensibilidad_delta_u(ideal, ciclos, factor=1.5, envolvente=corta)
        self.assertAlmostEqual(s["et_alterno_kj"], 10.225, places=12)
        self.assertAlmostEqual(s["meseta_desde_m"], 0.12, places=12)
        self.assertAlmostEqual(s["ciclos"][0]["eta_alterno"], 1.0 - 2.0 / 10.225, places=12)

    def test_clase_vacia_cuenta_con_el_ciclo_del_que_toma_su_valor(self):
        # Clases I, II, III y V con ciclo; la IV está vacía antes de δu y toma el ciclo de la V.
        sens = {"ciclos": [
            {"clase": "I", "ciclo": "c1", "diferencia": 0.001},
            {"clase": "II", "ciclo": "c2", "diferencia": 0.06},
            {"clase": "III", "ciclo": "c3", "diferencia": 0.2},
            {"clase": "V", "ciclo": "c5", "diferencia": 0.3},
        ]}
        cambios = cal.cambios_clases_tabla(sens)
        self.assertEqual([(c["clase"], c["clase_del_ciclo"], c["ciclo"], c["diferencia"]) for c in cambios],
                         [("I", "I", "c1", 0.001), ("II", "II", "c2", 0.06), ("III", "III", "c3", 0.2),
                          ("IV", "V", "c5", 0.3)])
        # Con ciclo propio en la IV, el de la clase V (que en la tabla vale 0) no cuenta: el mayor es el de la III.
        sens["ciclos"].insert(3, {"clase": "IV", "ciclo": "c4", "diferencia": 0.1})
        cambios = cal.cambios_clases_tabla(sens)
        self.assertEqual([c["ciclo"] for c in cambios], ["c1", "c2", "c3", "c4"])
        self.assertEqual(max(abs(c["diferencia"]) for c in cambios), 0.2)
        # Clases vacías seguidas toman el ciclo de la siguiente clase que lo tenga.
        self.assertEqual(cal.clase_del_ciclo("III", {"I", "II", "V"}), "V")
        self.assertEqual(cal.clase_del_ciclo("IV", {"I", "II", "V"}), "V")
        self.assertEqual(cal.clase_del_ciclo("I", {"II", "V"}), "II")
        self.assertEqual(cal.clase_del_ciclo("II", {"II", "V"}), "II")
        with self.assertRaises(cal.ErrorCalibracion):
            cal.clase_del_ciclo("III", {"I", "II"})

    def test_sensibilidad_de_la_tabla_incluye_la_clase_que_hereda_un_ciclo(self):
        # El valor de la nota es el mayor cambio entre los ciclos de los que salen las clases I a IV de la tabla,
        # calculado aquí con la regla de la clase vacía (el ciclo de la siguiente clase con ciclo).
        for clave in CALIBRADOS:
            with self.subTest(clave=clave):
                traza = traza_de(clave)
                rep = {c["clase_objetivo"]: c["nombre"] for c in traza["corridas"] if c["papel"] == "representativa"}
                por_ciclo = {f["ciclo"]: f["diferencia"] for f in traza["sensibilidad_delta_u"]["ciclos"]}
                fuente = {}
                for i, clase in enumerate(CLASES[1:5]):
                    fuente[clase] = clase if clase in rep else next(c for c in CLASES[i + 2:] if c in rep)
                mayor = max(abs(por_ciclo[rep[fuente[c]]]) for c in fuente)
                nota = next(n for n in traza["notas"] if n.startswith("Sensibilidad a δu"))
                self.assertIn(f"cambia hasta {mayor:.3f}".replace(".", ","), nota)
                self.assertEqual(
                    [(c["clase"], c["clase_del_ciclo"], c["ciclo"]) for c in traza["sensibilidad_delta_u"]["clases_I_a_IV"]],
                    [(c, fuente[c], rep[fuente[c]]) for c in fuente],
                )
                if clave == "thesis":
                    # μu = δu/δy ≈ 3,33 < 4: la clase IV está vacía y toma el ciclo de la clase V (hasta δu = 200 mm),
                    # que cambia más que los de las clases I a III.
                    self.assertEqual((fuente["IV"], rep["V"]), ("V", "ciclo_0200.000mm"))
                    self.assertEqual(mayor, abs(por_ciclo["ciclo_0200.000mm"]))
                    self.assertGreater(mayor, max(abs(por_ciclo[rep[c]]) for c in ("I", "II", "III")))
                    self.assertIn("clase IV, vacía antes de δu, con el ciclo ciclo_0200.000mm de la clase V", nota)

    def test_trazabilidad_registra_coherencia_sensibilidad_y_delta_u(self):
        for clave in CALIBRADOS:
            with self.subTest(clave=clave):
                traza = traza_de(clave)
                self.assertIn("verificacion_coherencia", traza)
                self.assertIn("sensibilidad_delta_u", traza)
                notas = " ".join(traza["notas"])
                self.assertIn("La clase V se fija en 0", notas)
                if traza["idealizacion"]["criterio_delta_u"] == "limite declarado":
                    self.assertIn("no representan el colapso", notas)
                    self.assertIn("doc/ch88_validation_reboot_master_plan.tex", notas)
                else:
                    self.assertEqual(traza["idealizacion"]["criterio_delta_u"], "0,8 Vmax")
                    self.assertIn("V <= 0,8 Vmax en la corrida monotónica de fall_n", notas)
                    self.assertIn("no un dato del ensayo", notas)
                with (DIR_DERIVADAS / f"eta_falln_{clave}.csv").open(encoding="utf-8", newline="") as fh:
                    fuente = next(csv.DictReader(fh))["fuente"]
                self.assertIn("cumple" if traza["verificacion_coherencia"]["cumple"] else "no cumple", fuente)


FALSO_FALLN = """
import json, os, shutil, sys
from pathlib import Path
args = sys.argv[1:]
def valor(op):
    return args[args.index(op) + 1] if op in args else None
if "--help" in args:
    print("fall_n simulado para las pruebas"); sys.exit(0)
salida, analisis, esp = Path(valor("--output-dir")), valor("--analysis"), valor("--specimen")
origen = Path(os.environ["FALSO_FALLN_DATOS"]) / esp
if analisis == "monotonic":
    corrida = origen / "monotonica"
else:
    dmax = max(float(l.split()[0]) for l in Path(valor("--protocol-csv")).read_text().splitlines() if l.strip())
    corrida = origen / f"ciclo_{dmax:08.3f}mm"
salida.mkdir(parents=True, exist_ok=True)
for n in ("comparison_hysteresis.csv", "comparison_protocol.csv", "runtime_manifest.json"):
    shutil.copyfile(corrida / n, salida / n)
if analisis == "cyclic" and (os.environ.get("FALSO_FALLN_BUILD") or os.environ.get("FALSO_FALLN_AXIAL")):
    m = json.loads((salida / "runtime_manifest.json").read_text(encoding="utf-8"))
    if os.environ.get("FALSO_FALLN_BUILD"):
        m["build"] = os.environ["FALSO_FALLN_BUILD"]
    if os.environ.get("FALSO_FALLN_AXIAL"):
        m["axial_compression_mn"] = float(os.environ["FALSO_FALLN_AXIAL"])
    (salida / "runtime_manifest.json").write_text(json.dumps(m), encoding="utf-8")
"""


class TestCalibrarConUnBinarioSimulado(unittest.TestCase):
    """calibrar(correr=True) con un «fall_n» simulado que devuelve las corridas guardadas: recorre todo el flujo."""

    def setUp(self):
        if not set(OBLIGATORIOS) <= set(CALIBRADOS):
            self.skipTest("no están las corridas guardadas de los especímenes calibrados")
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        script = self.dir / "falso_fall_n.py"
        script.write_text(FALSO_FALLN, encoding="utf-8")
        if os.name == "nt":
            self.exe = self.dir / "falso_fall_n.cmd"
            self.exe.write_text(f'@echo off\n"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        else:
            self.exe = script
            script.write_text(f"#!{sys.executable}\n" + FALSO_FALLN, encoding="utf-8")
            script.chmod(0o755)

    def calibrar(self, clave: str = "thesis", datos: Path | None = None, **entorno):
        variables = {"FALSO_FALLN_DATOS": str(datos or DIR_FALLN), **entorno}
        with mock.patch.dict(os.environ, variables):
            return cal.calibrar(clave, self.exe, dir_calibracion=self.dir / "calibracion", dir_derivadas=self.dir / "derivadas")

    def datos_sin_degradacion(self, clave: str) -> Path:
        """Monotónica sintética hasta el alcance del espécimen que no baja nunca: V sube de 100 a 130 kN."""
        esp = cal.ESPECIMENES[clave]
        dir_mono = self.dir / "datos" / clave / "monotonica"
        dir_mono.mkdir(parents=True)
        filas = ["step,p,drift_m,base_shear_MN"]
        n = round(esp.alcance_mm / 5.0)
        for i in range(n + 1):
            d = esp.alcance_mm / 1000.0 * i / n
            v = 10000.0 * d if d <= 0.01 else 100.0 + 30.0 * (d - 0.01) / (esp.alcance_mm / 1000.0 - 0.01)
            filas.append(f"{i},{i / n:.6f},{d:.9e},{-v / 1000.0:.9e}")
        (dir_mono / "comparison_hysteresis.csv").write_text("\n".join(filas) + "\n", encoding="utf-8")
        (dir_mono / "comparison_protocol.csv").write_text("step,p,target_drift_m\n0,0,0\n", encoding="utf-8")
        (dir_mono / "runtime_manifest.json").write_text(
            json.dumps({"status": "completed", "build": "falso", "analysis": "monotonic",
                        "axial_compression_mn": esp.carga_axial_mn}),
            encoding="utf-8",
        )
        return self.dir / "datos"

    def test_recalibracion_completa(self):
        self.assertTrue(cal.ejecutable_disponible(self.exe))
        for clave in OBLIGATORIOS:
            with self.subTest(clave=clave):
                traza = self.calibrar(clave)
                guardada = traza_de(clave)
                self.assertEqual(traza["eta_por_clase"], guardada["eta_por_clase"])
                self.assertEqual(
                    (self.dir / "derivadas" / f"eta_falln_{clave}.csv").read_text(encoding="utf-8"),
                    (DIR_DERIVADAS / f"eta_falln_{clave}.csv").read_text(encoding="utf-8"),
                )
                corridas = sorted(p.name for p in (self.dir / "calibracion" / clave).iterdir())
                self.assertEqual(corridas, sorted(p.name for p in (DIR_FALLN / clave).iterdir()))
        # Una segunda calibración limpia las corridas anteriores y no deja el directorio provisional.
        self.calibrar()
        self.assertFalse((self.dir / "calibracion" / ".thesis_en_curso").exists())

    def test_corrida_de_otro_binario_o_con_otra_carga_axial(self):
        with self.assertRaisesRegex(cal.ErrorCalibracion, "otro binario"):
            self.calibrar(FALSO_FALLN_BUILD="otro build")
        with self.assertRaisesRegex(cal.ErrorCalibracion, "carga axial"):
            self.calibrar(FALSO_FALLN_AXIAL="9.99")

    def test_ensayo_sin_degradacion_no_se_calibra_ni_deja_salidas(self):
        datos = self.datos_sin_degradacion("saatu6")
        with self.assertRaises(cal.SinDeltaUAdmisible) as ctx:
            self.calibrar("saatu6", datos)
        self.assertIn("no baja a 0,8 Vmax", str(ctx.exception))
        self.assertFalse((self.dir / "calibracion" / "saatu6").exists())
        self.assertFalse((self.dir / "calibracion" / ".saatu6_en_curso").exists())
        self.assertFalse((self.dir / "derivadas").exists())

    def test_main(self):
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida), self.assertRaises(SystemExit) as ctx:
            cal.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--sin-correr", salida.getvalue())
        self.assertIn("--comprobar", salida.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cal.main(["especimen_que_no_existe", "--sin-correr"])
        self.assertEqual(ctx.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cal.main(["--sin-correr", "--comprobar"])
        self.assertEqual(ctx.exception.code, 2)

    def test_main_con_un_ensayo_sin_delta_u_y_comprobar(self):
        datos = self.datos_sin_degradacion("saatu6")
        salida = io.StringIO()
        with mock.patch.dict(os.environ, {"FALSO_FALLN_DATOS": str(datos)}), \
                mock.patch.object(cal, "DIRECTORIO_CALIBRACION", self.dir / "calibracion"), \
                mock.patch.object(cal, "DIRECTORIO_DERIVADAS", self.dir / "derivadas"), \
                contextlib.redirect_stdout(salida):
            codigo = cal.main(["saatu6", "--exe", str(self.exe)])
            codigo_comprobar = cal.main(["--comprobar", "saatu6", "--exe", str(self.exe)])
        self.assertEqual(codigo, 1)
        self.assertEqual(codigo_comprobar, 0)
        texto = salida.getvalue()
        self.assertIn("saatu6: sin δu admisible", texto)
        self.assertIn("no baja a 0,8 Vmax después del pico", texto)
        self.assertFalse((self.dir / "calibracion" / "saatu6").exists())
        self.assertFalse((self.dir / "derivadas").exists())


if __name__ == "__main__":
    unittest.main()
