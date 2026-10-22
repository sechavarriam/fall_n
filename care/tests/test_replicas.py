# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas del módulo de réplicas (Reasenberg y Jones 1989) del prototipo pre-CaRe.

Los valores esperados se obtienen aparte del código probado: a mano (con la
aritmética escrita en los comentarios), con casos de solución exacta o con
métodos independientes de la forma cerrada (Simpson en malla logarítmica y
Monte Carlo por adelgazamiento). Prototipo de laboratorio: los parámetros son
los genéricos de California, no calibrados para Colombia.
"""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from precare import replicas
from precare.replicas import ParametrosRJ, Zona
from precare.tablas import ErrorTablas
from tests import util

# Parámetros genéricos de California de Reasenberg y Jones (1989), escritos aquí
# a partir del artículo y de la tabla v0-lab, no tomados del módulo.
GENERICOS = ParametrosRJ(a=-1.67, b=0.91, p=1.08, c=0.05)
MM = 7.4  # magnitud del sismo principal SGC-20260810 (2026-08-10)
ORDEN_NIVEL = {"bajo": 0, "medio": 1, "alto": 2}
FECHA_SISMO = date(2026, 8, 10)


def error_relativo(valor: float, referencia: float) -> float:
    return abs(valor - referencia) / abs(referencia)


class PruebaFormaCerrada(unittest.TestCase):
    """Forma cerrada del número esperado frente a soluciones exactas y a Simpson."""

    INTERVALOS = ((0.0, 1.0), (0.0, 30.0), (0.5, 3.0), (10.0, 40.0), (72.0, 102.0), (365.0, 395.0), (0.0, 3650.0))

    def test_soluciones_exactas(self) -> None:
        # Con a = 0, b = 1 y Mm - M = 7 - 6 = 1, el factor de magnitud es 10^(0 + 1 x 1) = 10.
        # Tasa con t = 9,95 y c = 0,05 (t + c = 10):
        #   p = 1 -> 10 x 10^-1 = 1;   p = 2 -> 10 x 10^-2 = 0,1
        self.assertAlmostEqual(replicas.tasa(9.95, 6.0, 7.0, ParametrosRJ(0.0, 1.0, 1.0, 0.05)), 1.0, places=12)
        self.assertAlmostEqual(replicas.tasa(9.95, 6.0, 7.0, ParametrosRJ(0.0, 1.0, 2.0, 0.05)), 0.1, places=12)
        # Número esperado con c = 1:
        #   p = 2,   [0, 1]:     10 x [1/(0 + 1) - 1/(1 + 1)] = 10 x 0,5 = 5
        #   p = 1,   [0, e - 1]: 10 x ln(e / 1) = 10
        #   p = 0,5, [0, 3]:     10 x [(3 + 1)^0,5 - (0 + 1)^0,5] / 0,5 = 10 x 1 / 0,5 = 20
        casos = ((2.0, 1.0, 5.0), (1.0, math.e - 1.0, 10.0), (0.5, 3.0, 20.0))
        for p, t2, esperado in casos:
            with self.subTest(p=p):
                par = ParametrosRJ(a=0.0, b=1.0, p=p, c=1.0)
                self.assertAlmostEqual(replicas.numero_esperado(0.0, t2, 6.0, 7.0, par), esperado, places=10)
                numerico = replicas.numero_esperado_numerico(0.0, t2, 6.0, 7.0, par)
                self.assertLess(error_relativo(numerico, esperado), 1e-6)

    def test_coincide_con_la_formula_del_articulo(self) -> None:
        # N = 10^(a + b (Mm - M)) [(t2 + c)^(1 - p) - (t1 + c)^(1 - p)] / (1 - p), evaluada aquí
        # directamente con potencias (el módulo usa una forma equivalente con expm1).
        for p in (0.8, 1.08, 1.5):
            par = ParametrosRJ(a=-1.67, b=0.91, p=p, c=0.05)
            for t1, t2 in self.INTERVALOS:
                with self.subTest(p=p, t1=t1, t2=t2):
                    k = 10.0 ** (-1.67 + 0.91 * (MM - 5.5))
                    directo = k * ((t2 + 0.05) ** (1 - p) - (t1 + 0.05) ** (1 - p)) / (1 - p)
                    self.assertLess(error_relativo(replicas.numero_esperado(t1, t2, 5.5, MM, par), directo), 1e-12)

    def _comparar_con_simpson(self, p: float) -> None:
        par = ParametrosRJ(a=-1.67, b=0.91, p=p, c=0.05)
        for m in (4.5, 5.5, 6.5):
            for t1, t2 in self.INTERVALOS:
                with self.subTest(p=p, m=m, t1=t1, t2=t2):
                    cerrada = replicas.numero_esperado(t1, t2, m, MM, par)
                    numerica = replicas.numero_esperado_numerico(t1, t2, m, MM, par)
                    self.assertGreater(cerrada, 0.0)
                    self.assertLess(error_relativo(numerica, cerrada), 1e-6)

    def test_cerrada_contra_numerica_p_distinto_de_1(self) -> None:
        for p in (0.6, 0.9, 1.08, 1.3, 2.0):
            self._comparar_con_simpson(p)

    def test_cerrada_contra_numerica_p_igual_1(self) -> None:
        self._comparar_con_simpson(1.0)

    def test_simpson_converge_con_orden_cuatro(self) -> None:
        # La integración numérica no usa la primitiva: su error frente a la forma cerrada
        # cae unas 2^4 = 16 veces cada vez que se duplica n (regla de Simpson).
        par = ParametrosRJ(a=-1.67, b=0.91, p=2.5, c=0.05)
        exacto = replicas.numero_esperado(0.0, 100.0, 5.5, MM, par)
        errores = [
            error_relativo(replicas.numero_esperado_numerico(0.0, 100.0, 5.5, MM, par, n=n), exacto)
            for n in (16, 32, 64, 128)
        ]
        for grueso, fino in zip(errores, errores[1:]):
            self.assertGreater(grueso / fino, 12.0)
            self.assertLess(grueso / fino, 20.0)
        self.assertGreater(errores[0], 1e-4)
        self.assertLess(error_relativo(replicas.numero_esperado_numerico(0.0, 100.0, 5.5, MM, par), exacto), 1e-9)
        # n impar se redondea al par siguiente.
        self.assertEqual(
            replicas.numero_esperado_numerico(0.0, 100.0, 5.5, MM, par, n=7),
            replicas.numero_esperado_numerico(0.0, 100.0, 5.5, MM, par, n=8),
        )

    def test_continuidad_en_p_igual_1(self) -> None:
        # La rama p != 1 tiende a la rama p = 1 sin cancelación numérica.
        base = replicas.numero_esperado(72.0, 102.0, 5.5, MM, ParametrosRJ(-1.67, 0.91, 1.0, 0.05))
        for p in (1.0 - 1e-9, 1.0 + 1e-9, 1.0 - 1e-6, 1.0 + 1e-6):
            with self.subTest(p=p):
                cerca = replicas.numero_esperado(72.0, 102.0, 5.5, MM, ParametrosRJ(-1.67, 0.91, p, 0.05))
                self.assertLess(error_relativo(cerca, base), 10.0 * abs(p - 1.0))

    def test_intervalo_vacio_y_aditividad(self) -> None:
        self.assertEqual(replicas.numero_esperado(30.0, 30.0, 5.5, MM, GENERICOS), 0.0)
        self.assertEqual(replicas.numero_esperado_numerico(30.0, 30.0, 5.5, MM, GENERICOS), 0.0)
        self.assertEqual(replicas.probabilidad(30.0, 30.0, 5.5, MM, GENERICOS), 0.0)
        for par in (GENERICOS, ParametrosRJ(-1.67, 0.91, 1.0, 0.05)):
            partes = replicas.numero_esperado(0.0, 10.0, 5.5, MM, par) + replicas.numero_esperado(10.0, 40.0, 5.5, MM, par)
            self.assertLess(error_relativo(partes, replicas.numero_esperado(0.0, 40.0, 5.5, MM, par)), 1e-12)

    def test_argumentos_invalidos(self) -> None:
        with self.assertRaisesRegex(ValueError, "anterior al sismo principal"):
            replicas.numero_esperado(-1.0, 10.0, 5.5, MM, GENERICOS)
        with self.assertRaisesRegex(ValueError, "invertido"):
            replicas.numero_esperado(10.0, 5.0, 5.5, MM, GENERICOS)
        with self.assertRaises(ValueError):
            replicas.probabilidad(float("nan"), 10.0, 5.5, MM, GENERICOS)
        with self.assertRaises(ValueError):
            replicas.tasa(-0.5, 5.5, MM, GENERICOS)
        with self.assertRaises(ValueError):
            replicas.numero_esperado_numerico(0.0, 10.0, 5.5, MM, GENERICOS, n=1)
        for c in (0.0, -0.05, float("nan")):
            with self.subTest(c=c), self.assertRaises(ValueError):
                ParametrosRJ(a=-1.67, b=0.91, p=1.08, c=c)
        with self.assertRaises(ValueError):
            ParametrosRJ(a=float("inf"), b=0.91, p=1.08, c=0.05)


class PruebaValoresAMano(unittest.TestCase):
    """Valores calculados a mano con los parámetros genéricos de la tabla v0-lab."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.zonas = replicas.cargar_zonas()

    def test_pacifico_centro_el_2026_10_21(self) -> None:
        # Cálculo a mano: zona pacifico_centro, inspección el 2026-10-21.
        #   t1 = días desde el 2026-08-10 = 21 (resto de agosto) + 30 (septiembre) + 21 (octubre) = 72
        #   t2 = t1 + ventana = 72 + 30 = 102
        #   K  = 10^(a + b (Mm - M_ref)) = 10^(-1,67 + 0,91 x (7,4 - 5,5)) = 10^(-1,67 + 1,729) = 10^0,059
        #      = exp(0,059 x 2,3025851) = exp(0,1358525) = 1,1455129
        #   (t2 + c)^(1 - p) = 102,05^-0,08 = exp(-0,08 x 4,6254629) = exp(-0,3700370) = 0,690708752
        #   (t1 + c)^(1 - p) =  72,05^-0,08 = exp(-0,08 x 4,2773603) = exp(-0,3421888) = 0,710214085
        #   integral = (0,690708752 - 0,710214085) / (1 - 1,08) = 0,019505333 / 0,08 = 0,2438167
        #   N = K x integral = 1,1455129 x 0,2438167 = 0,2792951
        #   P = 1 - exp(-0,2792951) = 1 - 0,7563167 = 0,2436833
        #   0,05 <= 0,2436833 < 0,30  ->  nivel "medio"
        nivel, det = replicas.nivel_zona(self.zonas["pacifico_centro"], "2026-10-21")
        self.assertEqual((det["t1_dias"], det["t2_dias"]), (72.0, 102.0))
        self.assertAlmostEqual(det["numero_esperado"], 0.2792951, delta=1e-6)
        self.assertAlmostEqual(det["probabilidad"], 0.2436833, delta=1e-6)
        self.assertEqual(nivel, "medio")
        self.assertAlmostEqual(replicas.probabilidad(72.0, 102.0, 5.5, MM, GENERICOS), 0.2436833, delta=1e-6)

    def test_pacifico_centro_a_los_10_dias(self) -> None:
        # Cálculo a mano: misma zona, inspección el 2026-08-20.
        #   t1 = 2026-08-20 - 2026-08-10 = 10 días;  t2 = 10 + 30 = 40
        #   K = 10^0,059 = 1,1455129 (misma zona y misma M_ref)
        #   40,05^-0,08 = exp(-0,08 x 3,6901287) = exp(-0,2952103) = 0,744375033
        #   10,05^-0,08 = exp(-0,08 x 2,3075726) = exp(-0,1846058) = 0,831431961
        #   integral = (0,744375033 - 0,831431961) / -0,08 = 0,087056928 / 0,08 = 1,0882116
        #   N = 1,1455129 x 1,0882116 = 1,2465604
        #   P = 1 - exp(-1,2465604) = 1 - 0,2874919 = 0,7125081
        #   0,7125081 >= 0,30  ->  nivel "alto"
        nivel, det = replicas.nivel_zona(self.zonas["pacifico_centro"], "2026-08-20")
        self.assertEqual((det["t1_dias"], det["t2_dias"]), (10.0, 40.0))
        self.assertAlmostEqual(det["numero_esperado"], 1.2465604, delta=1e-6)
        self.assertAlmostEqual(det["probabilidad"], 0.7125081, delta=1e-6)
        self.assertEqual(nivel, "alto")

    def test_narino_costa_el_2026_10_21(self) -> None:
        # Cálculo a mano: zona narino_costa (M_ref 6,5), inspección el 2026-10-21.
        #   t1 = 72, t2 = 102 (como en pacifico_centro), así que la integral es la misma: 0,2438167
        #   K = 10^(-1,67 + 0,91 x (7,4 - 6,5)) = 10^(-1,67 + 0,819) = 10^-0,851
        #     = exp(-0,851 x 2,3025851) = exp(-1,9594999) = 0,1409289
        #   N = 0,1409289 x 0,2438167 = 0,0343608
        #   P = 1 - exp(-0,0343608) = 0,0337772
        #   0,0337772 < 0,05  ->  nivel "bajo"
        nivel, det = replicas.nivel_zona(self.zonas["narino_costa"], "2026-10-21")
        self.assertAlmostEqual(det["numero_esperado"], 0.0343608, delta=1e-6)
        self.assertAlmostEqual(det["probabilidad"], 0.0337772, delta=1e-6)
        self.assertEqual(nivel, "bajo")

    def test_p_igual_1(self) -> None:
        # Cálculo a mano: datos de pacifico_centro el 2026-10-21, pero con p = 1.
        #   integral = ln(102,05 / 72,05) = 4,6254629 - 4,2773603 = 0,3481026
        #   N = 1,1455129 x 0,3481026 = 0,3987560
        #   P = 1 - exp(-0,3987560) = 1 - 0,6711544 = 0,3288456
        par = ParametrosRJ(a=-1.67, b=0.91, p=1.0, c=0.05)
        self.assertAlmostEqual(replicas.numero_esperado(72.0, 102.0, 5.5, MM, par), 0.3987560, delta=1e-6)
        self.assertAlmostEqual(replicas.probabilidad(72.0, 102.0, 5.5, MM, par), 0.3288456, delta=1e-6)

    def test_dia_del_sismo(self) -> None:
        # Cálculo a mano: inspección el mismo 2026-08-10 (t1 = 0, t2 = 30).
        #   30,05^-0,08 = exp(-0,08 x 3,4028627) = 0,7616798;  0,05^-0,08 = exp(0,08 x 2,9957323) = 1,2708152
        #   integral = (0,7616798 - 1,2708152) / -0,08 = 6,3641924
        #   pacifico_centro: N = 1,1455129 x 6,3641924 = 7,2902647;  P = 1 - exp(-7,2902647) = 0,9993179 -> alto
        #   narino_costa:    N = 0,1409289 x 6,3641924 = 0,8968985;  P = 1 - exp(-0,8968985) = 0,5921674 -> alto
        nivel, det = replicas.nivel_zona(self.zonas["pacifico_centro"], "2026-08-10")
        self.assertEqual(det["t1_dias"], 0.0)
        self.assertAlmostEqual(det["probabilidad"], 0.9993179, delta=1e-6)
        self.assertEqual(nivel, "alto")
        nivel, det = replicas.nivel_zona(self.zonas["narino_costa"], "2026-08-10")
        self.assertAlmostEqual(det["probabilidad"], 0.5921674, delta=1e-6)
        self.assertEqual(nivel, "alto")


class PruebaMonteCarlo(unittest.TestCase):
    """Probabilidad cerrada frente a la simulación de un proceso de Poisson no homogéneo."""

    N_SIM = 20_000
    CASOS = (
        # (caso, t1, t2, M, Mm, parámetros, semilla)
        ("pacifico_centro el 2026-10-21", 72.0, 102.0, 5.5, MM, GENERICOS, 20261021),
        ("pacifico_centro a los 10 días", 10.0, 40.0, 5.5, MM, GENERICOS, 20260820),
        ("narino_costa desde el sismo", 0.0, 30.0, 6.5, MM, GENERICOS, 20260810),
        ("p = 1", 72.0, 102.0, 5.5, MM, ParametrosRJ(-1.67, 0.91, 1.0, 0.05), 1989),
        ("p = 1,3", 2.0, 9.0, 6.0, MM, ParametrosRJ(-1.67, 0.91, 1.3, 0.05), 1173),
    )

    def test_probabilidad_contra_simulacion(self) -> None:
        for caso, t1, t2, m, mm, par, semilla in self.CASOS:
            with self.subTest(caso=caso):
                p = replicas.probabilidad(t1, t2, m, mm, par)
                self.assertTrue(0.02 < p < 0.98)  # caso informativo para la prueba binomial
                simulada = replicas.simular_probabilidad(t1, t2, m, mm, par, self.N_SIM, semilla)
                error_estandar = math.sqrt(p * (1.0 - p) / self.N_SIM)
                self.assertLessEqual(abs(simulada - p), 4.0 * error_estandar)

    def test_conteo_medio_contra_numero_esperado(self) -> None:
        # En un proceso de Poisson el conteo medio es N y su varianza también es N.
        rng = random.Random(4895)
        t1, t2 = 10.0, 40.0
        n_esperado = replicas.numero_esperado(t1, t2, 5.5, MM, GENERICOS)
        total = 0
        tiempos_validos = True
        for _ in range(self.N_SIM):
            tiempos = replicas.simular_eventos(t1, t2, 5.5, MM, GENERICOS, rng)
            tiempos_validos &= all(t1 <= t < t2 for t in tiempos) and tiempos == sorted(tiempos)
            total += len(tiempos)
        self.assertTrue(tiempos_validos)
        media = total / self.N_SIM
        self.assertLessEqual(abs(media - n_esperado), 4.0 * math.sqrt(n_esperado / self.N_SIM))

    def test_semilla_fija_reproducible(self) -> None:
        a = replicas.simular_probabilidad(10.0, 40.0, 5.5, MM, GENERICOS, 2000, 7)
        b = replicas.simular_probabilidad(10.0, 40.0, 5.5, MM, GENERICOS, 2000, 7)
        self.assertEqual(a, b)
        self.assertEqual(replicas.simular_probabilidad(30.0, 30.0, 5.5, MM, GENERICOS, 100, 7), 0.0)

    def test_argumentos_invalidos(self) -> None:
        for n_sim in (0, -5, 2.5):
            with self.subTest(n_sim=n_sim), self.assertRaises(ValueError):
                replicas.simular_probabilidad(10.0, 40.0, 5.5, MM, GENERICOS, n_sim, 1)
        with self.assertRaises(ValueError):
            replicas.simular_probabilidad(40.0, 10.0, 5.5, MM, GENERICOS, 100, 1)


class PruebaZonas(unittest.TestCase):
    """Tabla de zonas, nivel por fecha, decaimiento y zona manual."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.zonas = replicas.cargar_zonas()

    def test_tabla_por_defecto(self) -> None:
        ruta = util.RAIZ_CARE / "tablas" / "v0-lab" / "zonas_replicas.csv"
        self.assertEqual(replicas.RUTA_ZONAS_POR_DEFECTO.resolve(), ruta.resolve())
        self.assertEqual(list(self.zonas), ["pacifico_centro", "narino_costa", "enjambre_choco"])
        pc = self.zonas["pacifico_centro"]
        self.assertEqual(pc.municipios_divipola, ("27660", "27361", "27001", "27250"))
        self.assertEqual((pc.evento_id, pc.magnitud_principal, pc.fecha_principal), ("SGC-20260810", 7.4, "2026-08-10"))
        self.assertEqual(pc.parametros_rj, GENERICOS)
        self.assertEqual(replicas.PARAMETROS_GENERICOS, GENERICOS)
        self.assertEqual(
            (pc.m_referencia, pc.ventana_dias, pc.modo, pc.umbral_alto, pc.umbral_medio), (5.5, 30.0, "rj", 0.30, 0.05)
        )
        nc = self.zonas["narino_costa"]
        self.assertEqual(nc.municipios_divipola, ("52250", "52079", "52835"))
        self.assertEqual((nc.m_referencia, nc.parametros_rj), (6.5, GENERICOS))
        en = self.zonas["enjambre_choco"]
        self.assertEqual((en.modo, en.nivel_manual, en.municipios_divipola, en.parametros_rj), ("manual", "alto", (), None))
        self.assertEqual(replicas.cargar_zonas(ruta), self.zonas)
        self.assertEqual(replicas.cargar_zonas(ruta.parent), self.zonas)

    def test_umbrales_de_nivel(self) -> None:
        casos = {0.0: "bajo", 0.0499: "bajo", 0.05: "medio", 0.2999: "medio", 0.30: "alto", 1.0: "alto"}
        for prob, esperado in casos.items():
            with self.subTest(prob=prob):
                self.assertEqual(replicas.clasificar_nivel(prob, 0.30, 0.05), esperado)
        with self.assertRaises(ValueError):
            replicas.clasificar_nivel(1.5, 0.30, 0.05)

    def test_niveles_en_fecha(self) -> None:
        # 2026-10-21 (valores a mano de PruebaValoresAMano): 0,2437 -> medio; 0,0338 -> bajo; enjambre manual -> alto.
        self.assertEqual(
            replicas.niveles_en_fecha(self.zonas, "2026-10-21"),
            {"pacifico_centro": "medio", "narino_costa": "bajo", "enjambre_choco": "alto"},
        )
        # 2026-08-20 (t1 = 10): pacifico_centro 0,7125 -> alto;
        # narino_costa N = 0,1409289 x 1,0882116 = 0,1533604, P = 1 - exp(-0,1533604) = 0,1421795 -> medio.
        self.assertEqual(
            replicas.niveles_en_fecha(self.zonas, "2026-08-20"),
            {"pacifico_centro": "alto", "narino_costa": "medio", "enjambre_choco": "alto"},
        )

    def test_nivel_decae_y_no_sube(self) -> None:
        # Día 72 (2026-10-21), valores a mano de PruebaValoresAMano.
        nivel_dia_72 = {"pacifico_centro": "medio", "narino_costa": "bajo"}
        for zona_id in ("pacifico_centro", "narino_costa"):
            zona = self.zonas[zona_id]
            niveles: list[str] = []
            probabilidades: list[float] = []
            for d in range(0, 801):
                nivel, det = replicas.nivel_zona(zona, (FECHA_SISMO + timedelta(days=d)).isoformat())
                self.assertEqual(det["t1_dias"], float(d))
                niveles.append(nivel)
                probabilidades.append(det["probabilidad"])
            with self.subTest(zona=zona_id):
                self.assertTrue(all(despues < antes for antes, despues in zip(probabilidades, probabilidades[1:])))
                rangos = [ORDEN_NIVEL[n] for n in niveles]
                self.assertTrue(all(despues <= antes for antes, despues in zip(rangos, rangos[1:])))
                # Día 0: alto (prueba test_dia_del_sismo). Día 800, pacifico_centro, a mano:
                #   (830,05^-0,08 - 800,05^-0,08) / -0,08 = 0,0215326; N = 1,1455129 x 0,0215326 = 0,0246659;
                #   P = 0,0243642 < 0,05 -> bajo (narino_costa, con K menor, también).
                self.assertEqual((niveles[0], niveles[72], niveles[-1]), ("alto", nivel_dia_72[zona_id], "bajo"))
                self.assertIn("medio", niveles)

    def test_numero_esperado_decrece_con_el_tiempo(self) -> None:
        for par in (GENERICOS, ParametrosRJ(-1.67, 0.91, 1.0, 0.05), ParametrosRJ(-1.67, 0.91, 0.7, 0.05)):
            valores = [replicas.numero_esperado(t, t + 30.0, 5.5, MM, par) for t in range(0, 400, 7)]
            with self.subTest(p=par.p):
                self.assertTrue(all(despues < antes for antes, despues in zip(valores, valores[1:])))

    def test_detalle_y_vigencia(self) -> None:
        _, det = replicas.nivel_zona(self.zonas["pacifico_centro"], "2026-10-21")
        # 2026-10-21 + 30 días = 10 días para cerrar octubre + 20 de noviembre -> 2026-11-20.
        self.assertEqual((det["vigencia_desde"], det["vigencia_hasta"]), ("2026-10-21", "2026-11-20"))
        self.assertEqual(det["parametros"], {"a": -1.67, "b": 0.91, "p": 1.08, "c": 0.05})
        self.assertEqual((det["zona_id"], det["evento_id"], det["modo"]), ("pacifico_centro", "SGC-20260810", "rj"))
        self.assertEqual(det["nivel"], "medio")
        self.assertEqual(det["municipios_divipola"], ["27660", "27361", "27001", "27250"])
        self.assertIn("10.1126/science.243.4895.1173", det["fuente"])
        self.assertIn("24,4 %", det["explicacion"])
        self.assertIn("Nivel medio", det["explicacion"])
        self.assertIn("laboratorio", det["nota"])
        json.dumps(det)  # serializable para la plataforma

    def test_fecha_con_hora(self) -> None:
        zona = self.zonas["pacifico_centro"]
        base = replicas.nivel_zona(zona, "2026-10-21")
        for fecha in ("2026-10-21T08:30:00", "2026-10-21T15:30:00-05:00", "2026-10-21T23:59:59Z", date(2026, 10, 21)):
            with self.subTest(fecha=fecha):
                self.assertEqual(replicas.nivel_zona(zona, fecha), base)

    def test_zona_manual_del_enjambre(self) -> None:
        zona = self.zonas["enjambre_choco"]
        for fecha in ("2026-08-10", "2026-10-21", "2027-10-21", "2031-01-01"):
            with self.subTest(fecha=fecha):
                nivel, det = replicas.nivel_zona(zona, fecha)
                self.assertEqual(nivel, "alto")
                self.assertEqual((det["modo"], det["nivel"]), ("manual", "alto"))
                self.assertIsNone(det["probabilidad"])
                self.assertIsNone(det["numero_esperado"])
                self.assertEqual(det["parametros"], {})
                self.assertIn("fijado por el equipo", det["explicacion"])
        self.assertIsNone(zona.parametros_rj)

    def test_zona_manual_usa_el_nivel_de_la_tabla(self) -> None:
        zona = Zona(
            zona_id="enjambre_prueba", nombre="Enjambre de prueba", municipios_divipola=(),
            evento_id="SGC-20260810", magnitud_principal=7.4, fecha_principal="2026-08-10",
            a=None, b=None, p=None, c=None, m_referencia=None, ventana_dias=30.0,
            modo="manual", nivel_manual="medio", umbral_alto=0.30, umbral_medio=0.05,
        )
        self.assertEqual(replicas.nivel_zona(zona, "2026-08-11")[0], "medio")
        self.assertEqual(replicas.niveles_en_fecha([zona], "2027-08-11"), {"enjambre_prueba": "medio"})
        # Una zona modificada después de crearla se revisa otra vez antes de usarla.
        zona.nivel_manual = "muy alto"
        with self.assertRaises(ErrorTablas):
            replicas.nivel_zona(zona, "2026-08-11")

    def test_con_la_inspeccion_de_prueba_compartida(self) -> None:
        ins = util.inspeccion()  # Quibdó (27001), zona pacifico_centro, 2026-10-21
        self.assertEqual(replicas.niveles_en_fecha(self.zonas, ins.fecha)[ins.zona_replicas], "medio")
        self.assertEqual(replicas.zona_de_municipio(self.zonas, ins.edificacion.municipio_divipola), ins.zona_replicas)


class PruebaMunicipios(unittest.TestCase):
    """Asignación municipio (DIVIPOLA) -> zona de réplicas."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.zonas = replicas.cargar_zonas()

    def test_municipios_de_las_zonas(self) -> None:
        esperado = {
            "27660": "pacifico_centro",  # San José del Palmar
            "27361": "pacifico_centro",  # Istmina
            "27001": "pacifico_centro",  # Quibdó
            "27250": "pacifico_centro",  # El Litoral del San Juan
            "52250": "narino_costa",  # El Charco
            "52079": "narino_costa",  # Barbacoas
            "52835": "narino_costa",  # San Andrés de Tumaco
        }
        for codigo, zona_id in esperado.items():
            with self.subTest(codigo=codigo):
                self.assertEqual(replicas.zona_de_municipio(self.zonas, codigo), zona_id)

    def test_municipio_sin_zona(self) -> None:
        for codigo in ("05001", "5001", 5001, "99999", "", None):  # 05001 es Medellín
            with self.subTest(codigo=codigo):
                self.assertIsNone(replicas.zona_de_municipio(self.zonas, codigo))

    def test_formatos_del_codigo(self) -> None:
        self.assertEqual(replicas.zona_de_municipio(self.zonas, 27001), "pacifico_centro")
        self.assertEqual(replicas.zona_de_municipio(self.zonas, " 52835 "), "narino_costa")
        self.assertEqual(replicas.zona_de_municipio(self.zonas, "27001000"), "pacifico_centro")  # centro poblado
        self.assertEqual(replicas.zona_de_municipio(list(self.zonas.values()), "52079"), "narino_costa")

    def test_el_enjambre_se_asigna_aparte(self) -> None:
        self.assertEqual(self.zonas["enjambre_choco"].municipios_divipola, ())
        todos = [m for z in self.zonas.values() for m in z.municipios_divipola]
        self.assertNotIn("enjambre_choco", {replicas.zona_de_municipio(self.zonas, m) for m in todos})


ENCABEZADO = (
    "zona_id,nombre,municipios_divipola,evento_id,magnitud_principal,fecha_principal,"
    "a,b,p,c,m_referencia,ventana_dias,modo,nivel_manual,umbral_alto,umbral_medio"
)
FILA_RJ = "z_rj,Zona rj,27001;27361,EV-1,7.4,2026-08-10,-1.67,0.91,1.08,0.05,5.5,30,rj,,0.30,0.05"
FILA_MANUAL = "z_manual,Zona manual,,EV-1,7.4,2026-08-10,,,,,,30,manual,bajo,0.30,0.05"


class PruebaFechasYTablas(unittest.TestCase):
    """Fechas anteriores al sismo, fechas mal escritas y tablas de zonas inválidas."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.zonas = replicas.cargar_zonas()

    def _cargar(self, *filas: str, encabezado: str = ENCABEZADO) -> dict[str, Zona]:
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "zonas_replicas.csv"
            ruta.write_text("\n".join((encabezado, *filas)) + "\n", encoding="utf-8")
            return replicas.cargar_zonas(ruta)

    def test_fecha_anterior_al_sismo(self) -> None:
        for zona_id, zona in self.zonas.items():
            for fecha in ("2026-08-09", "2025-12-31"):
                with self.subTest(zona=zona_id, fecha=fecha):
                    with self.assertRaises(ValueError) as ctx:
                        replicas.nivel_zona(zona, fecha)
                    mensaje = str(ctx.exception)
                    for parte in ("anterior al sismo principal", "SGC-20260810", "2026-08-10", zona_id, fecha):
                        self.assertIn(parte, mensaje)
        with self.assertRaisesRegex(ValueError, "anterior al sismo principal"):
            replicas.niveles_en_fecha(self.zonas, "2026-08-09")

    def test_fecha_mal_escrita(self) -> None:
        for fecha in ("21/10/2026", "2026-13-01", "", "mañana"):
            with self.subTest(fecha=fecha), self.assertRaisesRegex(ValueError, "ISO 8601"):
                replicas.nivel_zona(self.zonas["pacifico_centro"], fecha)

    def test_tabla_propia_valida(self) -> None:
        zonas = self._cargar(FILA_RJ, FILA_MANUAL)
        self.assertEqual(list(zonas), ["z_rj", "z_manual"])
        self.assertEqual(zonas["z_rj"].municipios_divipola, ("27001", "27361"))
        self.assertEqual(replicas.niveles_en_fecha(zonas, "2026-10-21"), {"z_rj": "medio", "z_manual": "bajo"})
        # La zona también acepta los municipios con el formato de la tabla.
        zona = Zona(**{**zonas["z_rj"].a_dict(), "zona_id": "z_texto", "municipios_divipola": "27001; 27361"})
        self.assertEqual(zona.municipios_divipola, ("27001", "27361"))
        self.assertEqual(replicas.nivel_zona(zona, "2026-10-21")[0], "medio")

    def test_tablas_invalidas(self) -> None:
        malas = {
            "manual sin nivel": (FILA_MANUAL.replace("manual,bajo", "manual,"),),
            "manual con nivel desconocido": (FILA_MANUAL.replace("manual,bajo", "manual,altisimo"),),
            "rj sin c": (FILA_RJ.replace("1.08,0.05,5.5", "1.08,,5.5"),),
            "rj con c = 0": (FILA_RJ.replace("1.08,0.05,5.5", "1.08,0,5.5"),),
            "rj sin magnitud de referencia": (FILA_RJ.replace("0.05,5.5,30", "0.05,,30"),),
            "rj con nivel manual": (FILA_RJ.replace("rj,,", "rj,alto,"),),
            "umbrales invertidos": (FILA_RJ.replace("0.30,0.05", "0.05,0.30"),),
            "modo desconocido": (FILA_RJ.replace(",rj,", ",etas,"),),
            "fecha del sismo inválida": (FILA_RJ.replace("2026-08-10", "2026-13-10"),),
            "código DIVIPOLA inválido": (FILA_RJ.replace("27001;27361", "2700;27361"),),
            "número ilegible": (FILA_RJ.replace("-1.67", "menos uno"),),
            "ventana nula": (FILA_RJ.replace(",30,rj", ",0,rj"),),
            "municipio en dos zonas": (FILA_RJ, FILA_RJ.replace("z_rj", "z_rj2").replace("27361", "27250")),
            "zona repetida": (FILA_RJ, FILA_RJ.replace("27001;27361", "52835")),
            "tabla sin zonas": (),
        }
        for caso, filas in malas.items():
            with self.subTest(caso=caso), self.assertRaises(ErrorTablas):
                self._cargar(*filas)
        with self.assertRaisesRegex(ErrorTablas, "faltan las columnas ventana_dias"):
            self._cargar(
                FILA_RJ.replace(",30,rj", ",rj"), encabezado=ENCABEZADO.replace(",ventana_dias", "")
            )
        with self.assertRaisesRegex(ErrorTablas, "línea 2"):
            self._cargar(FILA_RJ.replace("1.08,0.05,5.5", "1.08,,5.5"))
        with self.assertRaisesRegex(ErrorTablas, "27001"):
            self._cargar(FILA_RJ, FILA_RJ.replace("z_rj", "z_rj2").replace("27361", "27250"))
        with tempfile.TemporaryDirectory() as directorio, self.assertRaises(ErrorTablas):
            replicas.cargar_zonas(Path(directorio) / "no_existe.csv")


if __name__ == "__main__":
    unittest.main()
