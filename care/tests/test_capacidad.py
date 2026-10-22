# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas del índice de capacidad residual R (precare.capacidad).

Los valores esperados están calculados a mano (la aritmética va en el
comentario de cada caso) o con la forma cerrada de la Ec. 3 de Nakano et al.
(2004), que usa los coeficientes del artículo y no lee las tablas.
"""

from __future__ import annotations

import copy
import random
import unittest

from precare.capacidad import TIPOS_EC3, q_elemento, r_critico, r_jbdpa_ec3, r_por_piso_direccion
from precare.modelo import CLASES, Elemento, ResultadoPiso
from precare.tablas import ErrorTablas, cargar_tablas

TABLAS = cargar_tablas()


def elementos_desde_conteos(conteos: dict[str, dict[str, int]], piso: int = 1, direccion: str = "X") -> list[Elemento]:
    """Elementos sin Q explícito (peso por defecto de su tipo) a partir de conteos tipo -> clase -> n."""
    lista = []
    for tipo, por_clase in conteos.items():
        for clase, n in por_clase.items():
            for i in range(n):
                lista.append(
                    Elemento(id=f"{tipo}-{clase}-{i}-{piso}{direccion}", piso=piso, direccion=direccion, tipo=tipo, clase=clase)
                )
    return lista


# Casos de la Ec. 3 calculados a mano. S = columna_fragil, M = columna_ductil,
# W = muro_sin_columnas, CW = columna_con_aletas, CWC = muro_con_columnas.
CASOS_A_MANO: list[tuple[str, dict[str, dict[str, int]], float]] = [
    (
        # S0 = 2, S2 = 1, M1 = 3, M4 = 1, CW3 = 1, CWC1 = 1
        # A0 = 2; A1 = 0,95*3 + 5,7*1 = 2,85 + 5,70 = 8,55; A2 = 0,6*1 = 0,60; A3 = 0,6*CW3 = 0,60
        # A4 = 0,1*M4 = 0,10; A5 = 0; Aorg = Ssum + Msum + 2 CWsum + 6 CWCsum = 3 + 4 + 2 + 6 = 15
        # R = (2 + 8,55 + 0,60 + 0,60 + 0,10) / 15 = 11,85 / 15 = 0,79
        "mixto con cuatro tipos",
        {"columna_fragil": {"0": 2, "II": 1}, "columna_ductil": {"I": 3, "IV": 1}, "columna_con_aletas": {"III": 1}, "muro_con_columnas": {"I": 1}},
        0.79,
    ),
    (
        # Una columna dúctil por clase: (1 + 0,95 + 0,75 + 0,5 + 0,1 + 0) / 6 = 3,30 / 6 = 0,55
        "una columna dúctil por clase",
        {"columna_ductil": {c: 1 for c in CLASES}},
        0.55,
    ),
    (
        # W0 = 3, W3 = 2, CWC2 = 1: A0 = 3; A2 = 3,6*1 = 3,6; A3 = 0,3*2 = 0,6; Aorg = 5 + 6*1 = 11
        # R = (3 + 3,6 + 0,6) / 11 = 7,2 / 11 = 0,654545...
        "muros con y sin columnas de borde",
        {"muro_sin_columnas": {"0": 3, "III": 2}, "muro_con_columnas": {"II": 1}},
        7.2 / 11,
    ),
    (
        # Cinco columnas frágiles de clase IV: A4 = 0,1*M4 = 0 (solo cuenta M4) -> R = 0 / 5 = 0
        "frágiles de clase IV",
        {"columna_fragil": {"IV": 5}},
        0.0,
    ),
    (
        # CW0 = 1, CW1 = 1, CW2 = 1: A0 = 2; A1 = 1,9; A2 = 1,2; Aorg = 2*3 = 6 -> R = 5,1 / 6 = 0,85
        "columnas con aletas",
        {"columna_con_aletas": {"0": 1, "I": 1, "II": 1}},
        0.85,
    ),
    (
        # Tres columnas dúctiles de clase I: (0,95 + 0,95 + 0,95) / 3 = 2,85 / 3 = 0,95 (borde de «leve»)
        "borde leve",
        {"columna_ductil": {"I": 3}},
        0.95,
    ),
    (
        # Dos dúctiles de clase I y una de clase III: (0,95 + 0,95 + 0,50) / 3 = 2,40 / 3 = 0,80 (borde de «ligero»)
        "borde ligero",
        {"columna_ductil": {"I": 2, "III": 1}},
        0.80,
    ),
    (
        # M0 = 3, M5 = 2: 3 / 5 = 0,60 (borde de «moderado»)
        "borde moderado",
        {"columna_ductil": {"0": 3, "V": 2}},
        0.60,
    ),
    (
        # S1 = 1, M2 = 2, W0 = 1, CW4 = 1, CWC3 = 1
        # A0 = W0 = 1; A1 = 0,95; A2 = 0,75*2 = 1,5; A3 = 1,8*1 = 1,8; A4 = 0,1*M4 = 0 (CW4 no aporta)
        # Aorg = 1 + 2 + 1 + 2*1 + 6*1 = 12 -> R = (1 + 0,95 + 1,5 + 1,8) / 12 = 5,25 / 12 = 0,4375
        "los cinco tipos",
        {"columna_fragil": {"I": 1}, "columna_ductil": {"II": 2}, "muro_sin_columnas": {"0": 1}, "columna_con_aletas": {"IV": 1}, "muro_con_columnas": {"III": 1}},
        0.4375,
    ),
    (
        # Todo sin daño: A0 = 2 + 2*1 + 6*1 = 10 = Aorg -> R = 1
        "sin daño",
        {"columna_ductil": {"0": 2}, "columna_con_aletas": {"0": 1}, "muro_con_columnas": {"0": 1}},
        1.0,
    ),
]


class PruebaQElemento(unittest.TestCase):
    def test_q_explicito_prevalece(self):
        e = Elemento(id="E1", piso=1, direccion="X", tipo="columna_ductil", clase="0", q=2.5)
        self.assertEqual(q_elemento(e, TABLAS), 2.5)

    def test_q_cero_explicito_no_usa_el_peso(self):
        e = Elemento(id="E1", piso=1, direccion="X", tipo="muro_con_columnas", clase="0", q=0.0)
        self.assertEqual(q_elemento(e, TABLAS), 0.0)

    def test_peso_por_defecto_por_tipo(self):
        # Pesos C de la JBDPA (brief §4): columnas y muro sin columnas 1, aletas 2, muro con columnas 6, nudo 0.
        esperados = {
            "columna_ductil": 1.0,
            "columna_fragil": 1.0,
            "muro_sin_columnas": 1.0,
            "columna_con_aletas": 2.0,
            "muro_con_columnas": 6.0,
            "muro_relleno": 1.0,
            "nudo": 0.0,
        }
        for tipo, peso in esperados.items():
            with self.subTest(tipo=tipo):
                e = Elemento(id="E1", piso=1, direccion="X", tipo=tipo, clase="0")
                self.assertEqual(q_elemento(e, TABLAS), peso)

    def test_tipo_desconocido(self):
        e = Elemento(id="E1", piso=1, direccion="X", tipo="viga", clase="0")
        with self.assertRaises(ErrorTablas):
            q_elemento(e, TABLAS)


class PruebaRPorPisoDireccion(unittest.TestCase):
    def test_caso_a_mano_varios_pisos(self):
        # Piso 1, X: dúctiles de clases 0, I, II y III -> (1 + 0,95 + 0,75 + 0,50) / 4 = 3,20 / 4 = 0,80
        # Piso 1, Y: muros con columnas (Q = 6) de clases I y III y una frágil de clase II
        #            -> (0,95*6 + 0,30*6 + 0,60*1) / 13 = (5,70 + 1,80 + 0,60) / 13 = 8,10 / 13
        # Piso 2, X: columna con aletas (Q = 2) de clase IV y dos dúctiles de clase I
        #            -> (0*2 + 0,95 + 0,95) / 4 = 1,90 / 4 = 0,475
        # Piso 2, Y: solo un nudo (Q = 0) -> no aparece. El nudo de piso 1 tampoco cuenta.
        elementos = [
            Elemento("N2Y", 2, "Y", "nudo", "III"),
            Elemento("M1Y1", 1, "Y", "muro_con_columnas", "I"),
            Elemento("A2X", 2, "X", "columna_con_aletas", "IV"),
            Elemento("C1X0", 1, "X", "columna_ductil", "0"),
            Elemento("C1X1", 1, "X", "columna_ductil", "I"),
            Elemento("M1Y3", 1, "Y", "muro_con_columnas", "III"),
            Elemento("C1X2", 1, "X", "columna_ductil", "II"),
            Elemento("C1X3", 1, "X", "columna_ductil", "III"),
            Elemento("F1Y2", 1, "Y", "columna_fragil", "II"),
            Elemento("C2X1a", 2, "X", "columna_ductil", "I"),
            Elemento("C2X1b", 2, "X", "columna_ductil", "I"),
            Elemento("N1X", 1, "X", "nudo", "V"),
        ]
        res = r_por_piso_direccion(elementos, TABLAS)
        self.assertEqual([(rp.piso, rp.direccion) for rp in res], [(1, "X"), (1, "Y"), (2, "X")])
        self.assertAlmostEqual(res[0].r, 0.80, places=12)
        self.assertAlmostEqual(res[1].r, 8.10 / 13, places=12)
        self.assertAlmostEqual(res[2].r, 0.475, places=12)
        self.assertEqual([rp.n_elementos for rp in res], [4, 3, 3])
        self.assertEqual([rp.q_total for rp in res], [4.0, 13.0, 4.0])
        critico = r_critico(res)
        self.assertEqual((critico.piso, critico.direccion), (2, "X"))

    def test_q_explicito_en_r(self):
        # Dúctil de clase III con Q = 3 y dúctil sin daño con Q = 1: (0,5*3 + 1*1) / 4 = 2,5 / 4 = 0,625
        elementos = [
            Elemento("A", 1, "X", "columna_ductil", "III", q=3.0),
            Elemento("B", 1, "X", "columna_ductil", "0", q=1.0),
        ]
        (rp,) = r_por_piso_direccion(elementos, TABLAS)
        self.assertAlmostEqual(rp.r, 0.625, places=12)
        self.assertEqual(rp.q_total, 4.0)

    def test_grupos_sin_q_se_omiten(self):
        elementos = [
            Elemento("N1", 1, "X", "nudo", "II"),
            Elemento("C0", 1, "Y", "columna_ductil", "II", q=0.0),
        ]
        self.assertEqual(r_por_piso_direccion(elementos, TABLAS), [])
        self.assertEqual(r_por_piso_direccion([], TABLAS), [])

    def test_bordes_exactos_sin_ruido_de_coma_flotante(self):
        # Sumadas en coma flotante, tres clases I dan 0,9499999999999998 y (I, I, III) 0,7999999999999999;
        # R redondeado a 12 decimales devuelve los valores exactos 0,95 y 0,80.
        self.assertLess((0.95 + 0.95 + 0.95) / 3, 0.95)
        self.assertLess((0.95 + 0.95 + 0.5) / 3, 0.80)
        for clases, esperado in ((("I", "I", "I"), 0.95), (("I", "I", "III"), 0.80)):
            with self.subTest(clases=clases):
                elementos = [Elemento(f"E{i}", 1, "X", "columna_ductil", c) for i, c in enumerate(clases)]
                (rp,) = r_por_piso_direccion(elementos, TABLAS)
                self.assertEqual(rp.r, esperado)
                self.assertEqual(TABLAS.banda(rp.r), "leve" if esperado == 0.95 else "ligero")

    def test_validacion_de_entradas(self):
        malos = [
            Elemento("E", 1, "Z", "columna_ductil", "I"),
            Elemento("E", 1, "x", "columna_ductil", "I"),
            Elemento("E", 1, "X", "columna_ductil", "VI"),
            Elemento("E", 1, "X", "columna_ductil", "I", q=-1.0),
            Elemento("E", 1, "X", "columna_ductil", "I", q=float("nan")),
            Elemento("E", "1", "X", "columna_ductil", "I"),
        ]
        for e in malos:
            with self.subTest(elemento=e):
                with self.assertRaises(ValueError):
                    r_por_piso_direccion([e], TABLAS)
        with self.assertRaises(ErrorTablas):
            r_por_piso_direccion([Elemento("E", 1, "X", "viga", "I")], TABLAS)


class PruebaRCritico(unittest.TestCase):
    def test_menor_r(self):
        res = [ResultadoPiso(1, "X", 0.9, 4, 4.0), ResultadoPiso(1, "Y", 0.7, 4, 4.0), ResultadoPiso(2, "X", 0.8, 4, 4.0)]
        self.assertEqual(r_critico(res), res[1])

    def test_empate_piso_menor_y_luego_x(self):
        res = [ResultadoPiso(2, "X", 0.6, 4, 4.0), ResultadoPiso(1, "Y", 0.6, 4, 4.0), ResultadoPiso(1, "X", 0.6, 4, 4.0)]
        self.assertEqual(r_critico(res), res[2])
        res = [ResultadoPiso(1, "Y", 0.5, 4, 4.0), ResultadoPiso(1, "X", 0.5, 4, 4.0)]
        self.assertEqual(r_critico(res).direccion, "X")
        res = [ResultadoPiso(3, "Y", 0.5, 4, 4.0), ResultadoPiso(2, "Y", 0.5, 4, 4.0)]
        self.assertEqual(r_critico(res).piso, 2)

    def test_empate_con_ruido_de_coma_flotante(self):
        # 0,6 y 0,6 + 1e-15 son el mismo R a 12 decimales: decide el piso menor.
        res = [ResultadoPiso(1, "Y", 0.6 + 1e-15, 4, 4.0), ResultadoPiso(2, "X", 0.6, 4, 4.0)]
        self.assertEqual((r_critico(res).piso, r_critico(res).direccion), (1, "Y"))

    def test_lista_vacia(self):
        self.assertIsNone(r_critico([]))


class PruebaEc3(unittest.TestCase):
    def test_casos_a_mano(self):
        for nombre, conteos, esperado in CASOS_A_MANO:
            with self.subTest(caso=nombre):
                self.assertAlmostEqual(r_jbdpa_ec3(conteos), esperado, places=12)

    def test_r_por_piso_coincide_con_ec3_en_los_casos_a_mano(self):
        for nombre, conteos, esperado in CASOS_A_MANO:
            with self.subTest(caso=nombre):
                (rp,) = r_por_piso_direccion(elementos_desde_conteos(conteos), TABLAS)
                self.assertAlmostEqual(rp.r, r_jbdpa_ec3(conteos), delta=1e-9)
                self.assertAlmostEqual(rp.r, esperado, delta=1e-9)

    def test_r_por_piso_coincide_con_ec3_en_conteos_aleatorios(self):
        rng = random.Random(20261021)
        comparados = 0
        for _ in range(300):
            conteos = {
                tipo: {c: rng.randint(0, 5) for c in CLASES if rng.random() < 0.6}
                for tipo in TIPOS_EC3
                if rng.random() < 0.8
            }
            if sum(n for por_clase in conteos.values() for n in por_clase.values()) == 0:
                continue
            (rp,) = r_por_piso_direccion(elementos_desde_conteos(conteos), TABLAS)
            self.assertAlmostEqual(rp.r, r_jbdpa_ec3(conteos), delta=1e-9, msg=str(conteos))
            comparados += 1
        self.assertGreater(comparados, 250)

    def test_ec3_por_grupo_en_un_edificio_aleatorio(self):
        # Varios pisos y direcciones mezclados: cada grupo debe coincidir con la Ec. 3 de sus propios conteos.
        rng = random.Random(56)
        elementos: list[Elemento] = []
        conteos_por_grupo: dict[tuple[int, str], dict[str, dict[str, int]]] = {}
        for i in range(400):
            piso, direccion = rng.randint(1, 4), rng.choice("XY")
            tipo, clase = rng.choice(TIPOS_EC3), rng.choice(CLASES)
            elementos.append(Elemento(f"E{i}", piso, direccion, tipo, clase))
            grupo = conteos_por_grupo.setdefault((piso, direccion), {})
            grupo.setdefault(tipo, {}).setdefault(clase, 0)
            grupo[tipo][clase] += 1
        res = r_por_piso_direccion(elementos, TABLAS)
        self.assertEqual([(rp.piso, rp.direccion) for rp in res], sorted(conteos_por_grupo))
        for rp in res:
            with self.subTest(piso=rp.piso, direccion=rp.direccion):
                self.assertAlmostEqual(rp.r, r_jbdpa_ec3(conteos_por_grupo[(rp.piso, rp.direccion)]), delta=1e-9)

    def test_la_verificacion_detecta_una_tabla_alterada(self):
        # La Ec. 3 no lee las tablas: si eta de la dúctil de clase II cambia a 0,70, las dos vías discrepan.
        alterada = copy.deepcopy(TABLAS)
        alterada.eta["columna_ductil"]["II"] = 0.70
        conteos = {"columna_ductil": {"0": 1, "II": 1}}
        # Ec. 3: (1 + 0,75) / 2 = 0,875; con la tabla alterada: (1 + 0,70) / 2 = 0,85
        self.assertAlmostEqual(r_jbdpa_ec3(conteos), 0.875, places=12)
        (rp,) = r_por_piso_direccion(elementos_desde_conteos(conteos), alterada)
        self.assertAlmostEqual(rp.r, 0.85, places=12)

    def test_ec3_redondea_a_doce_decimales(self):
        # Sin redondeo, 3·0,95/3 da 0,9499999999999998 en coma flotante y caería en «ligero».
        self.assertNotEqual((0.95 + 0.95 + 0.95) / 3, 0.95)
        self.assertEqual(r_jbdpa_ec3({"columna_ductil": {"I": 3}}), 0.95)
        (rp,) = r_por_piso_direccion([Elemento(f"C{i}", 1, "X", "columna_ductil", "I") for i in range(3)], TABLAS)
        self.assertEqual(rp.r, 0.95)
        self.assertEqual(TABLAS.banda(rp.r), "leve")

    def test_ec3_rechaza_entradas_invalidas(self):
        malos = [
            {},
            {"columna_ductil": {}},
            {"columna_ductil": {"0": 0}},
            {"muro_relleno": {"0": 1}},
            {"columna_ductil": {"VI": 1}},
            {"columna_ductil": {"I": -1}},
            {"columna_ductil": {"I": 1.5}},
        ]
        for conteos in malos:
            with self.subTest(conteos=conteos):
                with self.assertRaises(ValueError):
                    r_jbdpa_ec3(conteos)



class PruebaNudoSinQ(unittest.TestCase):
    """El nudo (peso 0) no entra en R: con un Q registrado mayor que cero subiría R aunque esté dañado."""

    def test_nudo_con_q_se_rechaza(self):
        elementos = [Elemento(f"C{i}", 1, "X", "columna_ductil", "I") for i in range(4)]
        (rp,) = r_por_piso_direccion(elementos + [Elemento("N1", 1, "X", "nudo", "V")], TABLAS)
        self.assertEqual((rp.n_elementos, rp.q_total, rp.r), (4, 4.0, 0.95))  # el nudo no cuenta
        (rp,) = r_por_piso_direccion(elementos + [Elemento("N1", 1, "X", "nudo", "V", q=0.0)], TABLAS)
        self.assertEqual(rp.n_elementos, 4)
        with self.assertRaisesRegex(ValueError, "no admite un Q registrado"):
            r_por_piso_direccion(elementos + [Elemento("N1", 1, "X", "nudo", "V", q=1.0)], TABLAS)


if __name__ == "__main__":
    unittest.main()
