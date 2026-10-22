# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de los controles de coherencia (precare.coherencia)."""

from __future__ import annotations

import ast
import copy
import dataclasses
import unittest
from pathlib import Path

from precare import coherencia
from precare.coherencia import CODIGOS_ALERTA, TIPOS_POR_SISTEMA, revisar
from precare.decision import evaluar
from precare.modelo import (
    SEVERIDADES_ALERTA,
    SISTEMAS,
    TIPOS_ELEMENTO,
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

# Severidades del brief (§5.3 y §5.2). El brief no fija la de zona_sin_nivel: se usa advertencia
# (no bloquea porque toma el nivel alto, pero obliga a revisar la ficha).
SEVERIDAD_ESPERADA = {
    "foto_faltante": "advertencia",
    "foto_relacion_muro_columna": "advertencia",
    "clase_incompatible_categoria": "bloqueante",
    "r_fuera_de_rango": "advertencia",
    "prevalente_sin_aplicar": "bloqueante",
    "tipologia_sin_tabla_propia": "informativa",
    "q_por_defecto": "informativa",
    "direccion_incompleta": "advertencia",
    "nudo_danado": "advertencia",
    "tipo_no_corresponde_al_sistema": "advertencia",
    "ingeniero_sin_matricula": "bloqueante",
    # Agregados tras la revisión del prototipo: tabla eta derivada en el laboratorio, sistema mixto (el DT pide
    # confirmar su tipología en la revisión) y zona declarada distinta de la del municipio (la genera decision).
    "tabla_eta_derivada": "advertencia",
    "sistema_mixto": "advertencia",
    "zona_sin_nivel": "advertencia",
    "zona_distinta_del_municipio": "advertencia",
    "sin_elementos": "bloqueante",
}


def tabla_derivada():
    """Tablas v0-lab con una fila de columna dúctil derivada en el laboratorio (distinta de la frágil)."""
    tablas = copy.deepcopy(TABLAS)
    tablas.eta["columna_ductil"] = {"0": 1.0, "I": 0.99, "II": 0.9, "III": 0.7, "IV": 0.3, "V": 0.0}
    tablas.tabla_propia["columna_ductil"] = False
    tablas.version = "v0-lab+prueba_derivada"
    return tablas


def evaluar_con(insp, nivel: str = "bajo", tablas=TABLAS):
    return evaluar(insp, tablas, niveles={ZONA: nivel}, ahora=AHORA)


def de_codigo(alertas, codigo: str):
    return [a for a in alertas if a.codigo == codigo]


def columnas(clases: list[str], piso: int = 1, direcciones: tuple[str, ...] = ("X", "Y"), tipo: str = "columna_ductil"):
    """Elementos con las clases dadas en cada dirección, todos con fotografía."""
    lista = []
    for d in direcciones:
        for i, c in enumerate(clases):
            ident = f"{tipo[:3]}{piso}{d}{i}"
            lista.append(Elemento(ident, piso, d, tipo, c, fotos=[f"{ident}.jpg"]))
    return lista


def piso_con_una_clase_v() -> list[Elemento]:
    """Piso 1: en X, 19 columnas sin daño y una de clase V -> R = 19/20 = 0,95 (leve); en Y, 20 sin daño -> R = 1."""
    lista = [Elemento(f"X{i}", 1, "X", "columna_ductil", "0") for i in range(19)]
    lista.append(Elemento("XV", 1, "X", "columna_ductil", "V", fotos=["xv.jpg"]))
    lista += [Elemento(f"Y{i}", 1, "Y", "columna_ductil", "0") for i in range(20)]
    return lista


class PruebaCasoLimpio(unittest.TestCase):
    def test_solo_q_por_defecto(self):
        # Clase I en las dos direcciones (sin foto: no es obligatoria), pórtico de concreto, ingeniero con matrícula.
        res = evaluar_con(util.inspeccion())
        self.assertEqual([(a.codigo, a.severidad) for a in res.alertas], [("q_por_defecto", "informativa")])


class PruebaCodigos(unittest.TestCase):
    def test_tabla_de_severidades(self):
        self.assertEqual(CODIGOS_ALERTA, SEVERIDAD_ESPERADA)
        self.assertTrue(set(CODIGOS_ALERTA.values()) <= set(SEVERIDADES_ALERTA))

    def test_cada_codigo_aparece_con_su_severidad(self):
        def prevalente_sin_aplicar():
            insp = util.inspeccion(prevalentes=[CondicionPrevalente("vecina_puede_caer", "D", fotos=["v.jpg"])])
            res = copy.deepcopy(evaluar_con(insp))
            res.categoria = "C"
            return revisar(insp, res, TABLAS)

        escenarios = {
            "foto_faltante": lambda: evaluar_con(
                util.inspeccion(elementos=util.elementos_uniformes("I") + [Elemento("SF", 1, "X", "columna_ductil", "II")])
            ).alertas,
            "foto_relacion_muro_columna": lambda: evaluar_con(
                util.inspeccion(edificacion=util.edificacion(sistema="portico_cr_relleno"))
            ).alertas,
            "clase_incompatible_categoria": lambda: evaluar_con(util.inspeccion(elementos=piso_con_una_clase_v())).alertas,
            "r_fuera_de_rango": lambda: evaluar_con(util.inspeccion(elementos=piso_con_una_clase_v())).alertas,
            "prevalente_sin_aplicar": prevalente_sin_aplicar,
            "tipologia_sin_tabla_propia": lambda: evaluar_con(
                util.inspeccion(elementos=columnas(["I"], tipo="muro_tierra"), edificacion=util.edificacion(sistema="tierra"))
            ).alertas,
            "q_por_defecto": lambda: evaluar_con(util.inspeccion()).alertas,
            "direccion_incompleta": lambda: evaluar_con(util.inspeccion(elementos=columnas(["I"] * 4, direcciones=("X",)))).alertas,
            "nudo_danado": lambda: evaluar_con(
                util.inspeccion(elementos=util.elementos_uniformes("I") + [Elemento("N1", 1, "X", "nudo", "IV", fotos=["n.jpg"])])
            ).alertas,
            "tipo_no_corresponde_al_sistema": lambda: evaluar_con(
                util.inspeccion(elementos=util.elementos_uniformes("I") + [Elemento("T1", 1, "X", "muro_tierra", "I")])
            ).alertas,
            "ingeniero_sin_matricula": lambda: evaluar_con(util.inspeccion(evaluador=util.evaluador(matricula=None))).alertas,
            "zona_sin_nivel": lambda: evaluar(util.inspeccion(), TABLAS, ahora=AHORA).alertas,
            "sin_elementos": lambda: evaluar_con(util.inspeccion(elementos=[])).alertas,
            "tabla_eta_derivada": lambda: evaluar_con(util.inspeccion(), tablas=tabla_derivada()).alertas,
            "sistema_mixto": lambda: evaluar_con(util.inspeccion(edificacion=util.edificacion(sistema="mixto"))).alertas,
            "zona_distinta_del_municipio": lambda: evaluar(
                util.inspeccion(zona_replicas="narino_costa"), TABLAS, {"narino_costa": "bajo", "pacifico_centro": "medio"},
                ahora=AHORA, zona_municipio="pacifico_centro",
            ).alertas,
        }
        self.assertEqual(set(escenarios), set(SEVERIDAD_ESPERADA))
        for codigo, escenario in escenarios.items():
            with self.subTest(codigo=codigo):
                encontradas = de_codigo(escenario(), codigo)
                self.assertTrue(encontradas, f"no apareció {codigo}")
                self.assertTrue(all(a.severidad == SEVERIDAD_ESPERADA[codigo] for a in encontradas))
                self.assertTrue(all(a.mensaje.strip() for a in encontradas))


class PruebaFotoFaltante(unittest.TestCase):
    def test_elemento_desde_la_clase_ii(self):
        extra = [
            Elemento("SF2", 1, "X", "columna_ductil", "II"),
            Elemento("SF5", 1, "Y", "columna_ductil", "V"),
            Elemento("CF2", 1, "X", "columna_ductil", "II", fotos=["c.jpg"]),
            Elemento("SF1", 1, "Y", "columna_ductil", "I"),
            Elemento("SF0", 1, "Y", "columna_ductil", "0"),
        ]
        res = evaluar_con(util.inspeccion(elementos=util.elementos_uniformes("I") + extra))
        self.assertEqual([a.referencia for a in de_codigo(res.alertas, "foto_faltante")], ["SF2", "SF5"])

    def test_clase_minima_sale_de_las_tablas(self):
        alterada = copy.deepcopy(TABLAS)
        alterada.parametros["coherencia"]["clase_min_foto"] = "III"
        extra = [Elemento("SF2", 1, "X", "columna_ductil", "II"), Elemento("SF3", 1, "X", "columna_ductil", "III")]
        res = evaluar_con(util.inspeccion(elementos=util.elementos_uniformes("I") + extra), tablas=alterada)
        self.assertEqual([a.referencia for a in de_codigo(res.alertas, "foto_faltante")], ["SF3"])

    def test_condicion_que_prevalece(self):
        sin = util.inspeccion(prevalentes=[CondicionPrevalente("inclinacion", "C")])
        self.assertEqual([a.referencia for a in de_codigo(evaluar_con(sin).alertas, "foto_faltante")], ["inclinacion"])
        con = util.inspeccion(prevalentes=[CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"])])
        self.assertEqual(de_codigo(evaluar_con(con).alertas, "foto_faltante"), [])

    def test_riesgo_de_caida(self):
        sin_foto = [
            NoEstructural(riesgo_caida=True),
            NoEstructural(elementos=[ElementoNoEstructural("cielo_raso", "moderado", riesgo_caida=True)]),
        ]
        for ne in sin_foto:
            with self.subTest(ne=ne):
                alertas = de_codigo(evaluar_con(util.inspeccion(no_estructural=ne)).alertas, "foto_faltante")
                self.assertEqual([a.referencia for a in alertas], ["no_estructural"])
        con_foto = [
            NoEstructural(riesgo_caida=True, fotos=["ne.jpg"]),
            NoEstructural(elementos=[ElementoNoEstructural("cielo_raso", "moderado", riesgo_caida=True, fotos=["c.jpg"])]),
            NoEstructural(nivel="severo"),  # sin riesgo de caída no se exige foto
        ]
        for ne in con_foto:
            with self.subTest(ne=ne):
                self.assertEqual(de_codigo(evaluar_con(util.inspeccion(no_estructural=ne)).alertas, "foto_faltante"), [])


class PruebaFotoRelacionMuroColumna(unittest.TestCase):
    def test_sistemas_que_la_exigen(self):
        casos = [
            ("portico_cr_relleno", "columna_ductil", {}, True),
            ("portico_cr_relleno", "columna_ductil", {"relacion_muro_columna": []}, True),
            ("portico_cr_relleno", "columna_ductil", {"relacion_muro_columna": ["rmc.jpg"]}, False),
            ("mamposteria_confinada", "muro_mamposteria", {}, True),
            ("mamposteria_confinada", "muro_mamposteria", {"relacion_muro_columna": ["rmc.jpg"]}, False),
            ("portico_cr", "columna_ductil", {}, False),
            ("mamposteria_no_reforzada", "muro_mamposteria", {}, False),
        ]
        for sistema, tipo, fotos, espera in casos:
            with self.subTest(sistema=sistema, fotos=fotos):
                insp = util.inspeccion(
                    elementos=columnas(["I"] * 2, tipo=tipo), edificacion=util.edificacion(sistema=sistema), fotos_generales=fotos
                )
                alertas = de_codigo(evaluar_con(insp).alertas, "foto_relacion_muro_columna")
                self.assertEqual(len(alertas), 1 if espera else 0)


class PruebaClaseIncompatible(unittest.TestCase):
    def test_clase_v_en_el_piso_critico_con_a(self):
        res = evaluar_con(util.inspeccion(elementos=piso_con_una_clase_v()))
        self.assertEqual((res.r_min, res.piso_critico, res.categoria), (0.95, 1, "A"))
        alertas = de_codigo(res.alertas, "clase_incompatible_categoria")
        self.assertEqual([(a.severidad, a.referencia) for a in alertas], [("bloqueante", "piso 1")])
        self.assertIn("XV", alertas[0].mensaje)

    def test_con_categoria_c_no_hay_alerta(self):
        insp = util.inspeccion(elementos=piso_con_una_clase_v(), prevalentes=[CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"])])
        res = evaluar_con(insp)
        self.assertEqual(res.categoria, "C")
        self.assertEqual(de_codigo(res.alertas, "clase_incompatible_categoria"), [])

    def test_clase_v_fuera_del_piso_critico(self):
        # Piso 2 con clase II en X e Y: R = 0,75 < 0,95 -> el piso crítico es el 2, que no tiene clase V.
        res = evaluar_con(util.inspeccion(elementos=piso_con_una_clase_v() + columnas(["II"] * 4, piso=2)))
        self.assertEqual((res.piso_critico, res.categoria), (2, "B"))
        self.assertEqual(de_codigo(res.alertas, "clase_incompatible_categoria"), [])

    def test_ficha_modificada_a_b(self):
        insp = util.inspeccion(elementos=columnas(["V"] * 2))
        res = evaluar_con(insp)
        self.assertEqual((res.categoria, de_codigo(res.alertas, "clase_incompatible_categoria")), ("D", []))
        for cat, n in (("B", 1), ("A", 1), ("C", 0)):
            with self.subTest(categoria=cat):
                modificada = copy.deepcopy(res)
                modificada.categoria = cat
                self.assertEqual(len(de_codigo(revisar(insp, modificada, TABLAS), "clase_incompatible_categoria")), n)


class PruebaRFueraDeRango(unittest.TestCase):
    def test_clase_iv_o_v_con_r_leve(self):
        res = evaluar_con(util.inspeccion(elementos=piso_con_una_clase_v()))
        alertas = de_codigo(res.alertas, "r_fuera_de_rango")
        self.assertEqual([a.referencia for a in alertas], ["piso 1 X"])
        self.assertIn("XV", alertas[0].mensaje)

    def test_clase_v_con_r_menor_que_095(self):
        # X: 9 sin daño y 1 de clase V -> R = 9/10 = 0,90 < 0,95: no hay alerta.
        elementos = [Elemento(f"X{i}", 1, "X", "columna_ductil", "0") for i in range(9)]
        elementos += [Elemento("XV", 1, "X", "columna_ductil", "V", fotos=["v.jpg"])]
        elementos += [Elemento(f"Y{i}", 1, "Y", "columna_ductil", "0") for i in range(10)]
        res = evaluar_con(util.inspeccion(elementos=elementos))
        self.assertEqual(res.r_min, 0.9)
        self.assertEqual(de_codigo(res.alertas, "r_fuera_de_rango"), [])

    def test_mitad_de_q_en_clase_iii_con_tabla_alterada(self):
        # X: una dúctil sin daño y una de clase III -> la mitad de Q tiene clase III.
        elementos = columnas(["0", "III"], direcciones=("X",)) + columnas(["0", "0"], direcciones=("Y",))
        insp = util.inspeccion(elementos=elementos)
        for eta_iii, r_esperado, n in ((0.60, 0.80, 1), (0.58, 0.79, 0), (0.50, 0.75, 0)):
            with self.subTest(eta_iii=eta_iii):
                alterada = copy.deepcopy(TABLAS)
                alterada.eta["columna_ductil"]["III"] = eta_iii
                res = evaluar_con(insp, tablas=alterada)
                self.assertAlmostEqual(res.r_por_piso[0].r, r_esperado, places=12)  # (1 + eta_III) / 2
                self.assertEqual(len(de_codigo(res.alertas, "r_fuera_de_rango")), n)

    def test_fraccion_de_q_y_no_de_conteo(self):
        # Un muro con columnas de clase III (Q = 6) y seis dúctiles sin daño (Q = 1): 6/12 = 0,5 de Q en clase III.
        # R = (0,3*6 + 6)/12 = 7,8/12 = 0,65; si la ficha dijera 0,85, R estaría fuera de rango.
        muro = [Elemento("M3", 1, "X", "muro_con_columnas", "III", fotos=["m.jpg"])]
        seis = [Elemento(f"C{i}", 1, "X", "columna_ductil", "0") for i in range(6)]
        insp = util.inspeccion(elementos=muro + seis + columnas(["0"], direcciones=("Y",)))
        res = evaluar_con(insp)
        self.assertAlmostEqual(res.r_por_piso[0].r, 0.65, places=12)
        self.assertEqual(de_codigo(res.alertas, "r_fuera_de_rango"), [])
        modificada = copy.deepcopy(res)
        modificada.r_por_piso[0].r = 0.85
        self.assertEqual(len(de_codigo(revisar(insp, modificada, TABLAS), "r_fuera_de_rango")), 1)
        # Con una sola dúctil de clase III en lugar del muro, solo 1/7 de Q tiene clase III: no hay alerta.
        insp_b = util.inspeccion(elementos=[Elemento("C3", 1, "X", "columna_ductil", "III", fotos=["c.jpg"])] + seis + columnas(["0"], direcciones=("Y",)))
        res_b = copy.deepcopy(evaluar_con(insp_b))
        res_b.r_por_piso[0].r = 0.85
        self.assertEqual(de_codigo(revisar(insp_b, res_b, TABLAS), "r_fuera_de_rango"), [])


class PruebaPrevalenteSinAplicar(unittest.TestCase):
    def test_categoria_menos_restrictiva_que_la_condicion(self):
        casos = [
            (CondicionPrevalente("vecina_puede_caer", "D", fotos=["v.jpg"]), "C", 1),
            (CondicionPrevalente("vecina_puede_caer", "D", fotos=["v.jpg"]), "D", 0),
            (CondicionPrevalente("colapso_parcial", "C", fotos=["c.jpg"]), "C", 1),
            (CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"]), "B", 1),
            (CondicionPrevalente("inclinacion", "B", fotos=["i.jpg"]), "B", 1),
            (CondicionPrevalente("inclinacion", "C", fotos=["i.jpg"]), "C", 0),
        ]
        for cond, categoria, n in casos:
            with self.subTest(codigo=cond.codigo, registrada=cond.categoria, final=categoria):
                insp = util.inspeccion(prevalentes=[cond])
                res = evaluar_con(insp)
                self.assertEqual(de_codigo(res.alertas, "prevalente_sin_aplicar"), [])  # el motor siempre la aplica
                modificada = copy.deepcopy(res)
                modificada.categoria = categoria
                alertas = de_codigo(revisar(insp, modificada, TABLAS), "prevalente_sin_aplicar")
                self.assertEqual(len(alertas), n)
                if n:
                    self.assertEqual((alertas[0].severidad, alertas[0].referencia), ("bloqueante", cond.codigo))


class PruebaTipologiaYQ(unittest.TestCase):
    def test_tipologia_sin_tabla_propia(self):
        tipos = ["muro_mamposteria", "muro_tierra", "elemento_acero", "panel_madera", "muro_relleno"]
        elementos = [Elemento(f"E{i}{d}", 1, d, t, "I") for i, t in enumerate(tipos) for d in ("X", "Y")]
        res = evaluar_con(util.inspeccion(elementos=elementos, edificacion=util.edificacion(sistema="mixto")))
        alertas = de_codigo(res.alertas, "tipologia_sin_tabla_propia")
        self.assertEqual([a.referencia for a in alertas], tipos)
        self.assertTrue(all(a.severidad == "informativa" for a in alertas))

    def test_tipos_con_tabla_propia_o_sin_q(self):
        res = evaluar_con(util.inspeccion())
        self.assertEqual(de_codigo(res.alertas, "tipologia_sin_tabla_propia"), [])
        elementos = util.elementos_uniformes("I") + [Elemento("R0", 1, "X", "muro_relleno", "I", q=0.0)]
        res = evaluar_con(util.inspeccion(elementos=elementos, edificacion=util.edificacion(sistema="mixto")))
        self.assertEqual(de_codigo(res.alertas, "tipologia_sin_tabla_propia"), [])

    def test_q_por_defecto(self):
        res = evaluar_con(util.inspeccion())
        (alerta,) = de_codigo(res.alertas, "q_por_defecto")
        self.assertIn("8 de 8", alerta.mensaje)
        # Dos con Q explícito y seis con el peso por defecto.
        elementos = util.elementos_uniformes("I")
        elementos[0].q, elementos[5].q = 1.0, 1.5
        (alerta,) = de_codigo(evaluar_con(util.inspeccion(elementos=elementos)).alertas, "q_por_defecto")
        self.assertIn("6 de 8", alerta.mensaje)
        # Los nudos (peso 0) no cuentan.
        elementos = util.elementos_uniformes("I") + [Elemento("N1", 1, "X", "nudo", "0"), Elemento("N2", 1, "Y", "nudo", "0")]
        (alerta,) = de_codigo(evaluar_con(util.inspeccion(elementos=elementos)).alertas, "q_por_defecto")
        self.assertIn("8 de 8", alerta.mensaje)

    def test_sin_q_por_defecto_si_todos_tienen_q(self):
        elementos = util.elementos_uniformes("I")
        for e in elementos:
            e.q = 1.0
        self.assertEqual(de_codigo(evaluar_con(util.inspeccion(elementos=elementos)).alertas, "q_por_defecto"), [])


class PruebaDireccionIncompleta(unittest.TestCase):
    def test_piso_critico_con_una_sola_direccion(self):
        res = evaluar_con(util.inspeccion(elementos=columnas(["I"] * 4, direcciones=("X",))))
        alertas = de_codigo(res.alertas, "direccion_incompleta")
        self.assertEqual([(a.severidad, a.referencia) for a in alertas], [("advertencia", "piso 1")])
        self.assertIn("Y", alertas[0].mensaje)

    def test_dos_direcciones(self):
        self.assertEqual(de_codigo(evaluar_con(util.inspeccion()).alertas, "direccion_incompleta"), [])

    def test_otro_piso_incompleto_no_cuenta(self):
        # Piso 1 completo con clase III (R = 0,50, crítico); piso 2 solo en X y sin daño (R = 1).
        elementos = columnas(["III"] * 2) + columnas(["0"] * 2, piso=2, direcciones=("X",))
        res = evaluar_con(util.inspeccion(elementos=elementos))
        self.assertEqual(res.piso_critico, 1)
        self.assertEqual(de_codigo(res.alertas, "direccion_incompleta"), [])

    def test_direccion_solo_con_nudos(self):
        elementos = columnas(["I"] * 2, direcciones=("X",)) + [Elemento("NY", 1, "Y", "nudo", "0")]
        res = evaluar_con(util.inspeccion(elementos=elementos))
        self.assertEqual(len(de_codigo(res.alertas, "direccion_incompleta")), 1)


class PruebaNudo(unittest.TestCase):
    def test_nudo_con_clase_iv_o_v(self):
        for clase, n in (("IV", 1), ("V", 1), ("III", 0), ("0", 0)):
            with self.subTest(clase=clase):
                elementos = util.elementos_uniformes("I") + [Elemento("N1", 1, "X", "nudo", clase, fotos=["n.jpg"])]
                alertas = de_codigo(evaluar_con(util.inspeccion(elementos=elementos)).alertas, "nudo_danado")
                self.assertEqual(len(alertas), n)
                if n:
                    self.assertEqual((alertas[0].severidad, alertas[0].referencia), ("advertencia", "N1"))

    def test_columna_con_clase_iv_no_es_nudo(self):
        elementos = util.elementos_uniformes("I") + [Elemento("C4", 1, "X", "columna_ductil", "IV", fotos=["c.jpg"])]
        self.assertEqual(de_codigo(evaluar_con(util.inspeccion(elementos=elementos)).alertas, "nudo_danado"), [])


class PruebaTipoSistema(unittest.TestCase):
    def alertas(self, sistema: str, tipos: list[str]):
        elementos = [Elemento(f"E{i}{d}", 1, d, t, "I") for i, t in enumerate(tipos) for d in ("X", "Y")]
        insp = util.inspeccion(
            elementos=elementos,
            edificacion=util.edificacion(sistema=sistema),
            fotos_generales={"relacion_muro_columna": ["rmc.jpg"]},
        )
        return de_codigo(evaluar_con(insp).alertas, "tipo_no_corresponde_al_sistema")

    def test_tipos_ajenos(self):
        (a,) = self.alertas("portico_cr", ["columna_ductil", "muro_relleno"])
        self.assertEqual(a.referencia, "muro_relleno")
        (a,) = self.alertas("portico_cr", ["columna_ductil", "muro_tierra", "muro_tierra"])
        self.assertEqual(a.referencia, "muro_tierra")
        self.assertIn("E1X, E1Y, E2X, E2Y", a.mensaje)
        (a,) = self.alertas("mamposteria_no_reforzada", ["muro_mamposteria", "columna_ductil"])
        self.assertEqual(a.referencia, "columna_ductil")

    def test_tipos_propios(self):
        casos = [
            ("bahareque", ["panel_madera"]),
            ("madera", ["panel_madera"]),
            ("tierra", ["muro_tierra"]),
            ("acero", ["elemento_acero", "muro_relleno"]),
            ("portico_cr_relleno", ["columna_ductil", "muro_relleno", "nudo"]),
            ("muro_cr", ["muro_con_columnas", "muro_sin_columnas", "columna_con_aletas"]),
            ("mamposteria_confinada", ["muro_mamposteria", "columna_fragil"]),
            ("mixto", list(TIPOS_ELEMENTO)),
        ]
        for sistema, tipos in casos:
            with self.subTest(sistema=sistema):
                self.assertEqual(self.alertas(sistema, tipos), [])

    def test_sistema_desconocido(self):
        (a,) = self.alertas("prefabricado", ["columna_ductil"])
        self.assertEqual(a.referencia, "prefabricado")

    def test_cobertura_de_la_tabla(self):
        self.assertEqual(set(TIPOS_POR_SISTEMA), set(SISTEMAS))
        self.assertEqual(TIPOS_POR_SISTEMA["mixto"], frozenset(TIPOS_ELEMENTO))
        for sistema, tipos in TIPOS_POR_SISTEMA.items():
            with self.subTest(sistema=sistema):
                self.assertTrue(tipos)
                self.assertTrue(tipos <= set(TIPOS_ELEMENTO))
        usados = set().union(*(t for s, t in TIPOS_POR_SISTEMA.items() if s != "mixto"))
        self.assertEqual(usados, set(TIPOS_ELEMENTO))


class PruebaCoherenciaConElFormulario(unittest.TestCase):
    def test_lo_que_ofrece_el_formulario_no_genera_alerta(self):
        # El formulario filtra los tipos por sistema; nada de lo que ofrece debe disparar tipo_no_corresponde_al_sistema.
        try:
            from precare import formulario
        except ImportError:
            self.skipTest("precare.formulario no está disponible")
        tipos_formulario = getattr(formulario, "TIPOS_POR_SISTEMA", None)
        if tipos_formulario is None:
            self.skipTest("precare.formulario no define TIPOS_POR_SISTEMA")
        for sistema, tipos in tipos_formulario.items():
            with self.subTest(sistema=sistema):
                self.assertIn(sistema, TIPOS_POR_SISTEMA)
                self.assertLessEqual(set(tipos), TIPOS_POR_SISTEMA[sistema])


class PruebaFirma(unittest.TestCase):
    def test_ingeniero_con_matricula(self):
        for ev in (util.evaluador(), util.evaluador(rol="Ingeniero")):
            with self.subTest(rol=ev.rol):
                self.assertEqual(de_codigo(evaluar_con(util.inspeccion(evaluador=ev)).alertas, "ingeniero_sin_matricula"), [])

    def test_sin_rol_de_ingeniero_o_sin_matricula(self):
        malos = [
            util.evaluador(rol="evaluador"),
            util.evaluador(rol="revisor"),
            util.evaluador(matricula=None),
            util.evaluador(matricula=""),
            util.evaluador(matricula="   "),
            util.evaluador(rol="evaluador", matricula=None),
        ]
        for ev in malos:
            with self.subTest(rol=ev.rol, matricula=ev.matricula):
                res = evaluar_con(util.inspeccion(evaluador=ev))
                alertas = de_codigo(res.alertas, "ingeniero_sin_matricula")
                self.assertEqual([(a.severidad, a.referencia) for a in alertas], [("bloqueante", ev.id)])
                self.assertTrue(res.requiere_segundo_nivel)


class PruebaIndependencia(unittest.TestCase):
    def test_no_importa_decision(self):
        fuente = Path(coherencia.__file__).read_text(encoding="utf-8")
        for nodo in ast.walk(ast.parse(fuente)):
            if isinstance(nodo, ast.Import):
                self.assertFalse(any("decision" in n.name for n in nodo.names))
            elif isinstance(nodo, ast.ImportFrom):
                self.assertNotIn("decision", nodo.module or "")
                self.assertFalse(any("decision" in n.name for n in nodo.names))

    def test_revisar_no_modifica_sus_entradas(self):
        insp = util.inspeccion(elementos=piso_con_una_clase_v(), prevalentes=[CondicionPrevalente("inclinacion", "C")])
        res = evaluar_con(insp)
        antes_insp, antes_res = dataclasses.asdict(insp), res.a_dict()
        revisar(insp, res, TABLAS)
        self.assertEqual(dataclasses.asdict(insp), antes_insp)
        self.assertEqual(res.a_dict(), antes_res)



class PruebaCorrecciones(unittest.TestCase):
    """Controles agregados o corregidos tras la revisión adversarial del prototipo."""

    def test_elementos_danados_con_q_cero(self):
        # Dos columnas de clase IV con Q = 0 en X: R se calcula con las otras dos (clase 0) y da 1.
        elementos = util.elementos_uniformes("0", n_por_direccion=4)
        elementos[0] = Elemento("P1X0", 1, "X", "columna_ductil", "IV", q=0.0, fotos=["f.jpg"])
        elementos[1] = Elemento("P1X1", 1, "X", "columna_fragil", "IV", q=0.0, fotos=["g.jpg"])
        res = evaluar_con(util.inspeccion(elementos=elementos), "alto")
        self.assertEqual([(p.piso, p.direccion, p.r) for p in res.r_por_piso], [(1, "X", 1.0), (1, "Y", 1.0)])
        (alerta,) = de_codigo(res.alertas, "r_fuera_de_rango")
        self.assertEqual(alerta.severidad, "advertencia")
        self.assertIn("P1X0, P1X1", alerta.mensaje)
        self.assertIn("Q = 0", alerta.mensaje)
        self.assertTrue(res.requiere_segundo_nivel)

    def test_direccion_con_todo_q_cero_y_dano_grave(self):
        elementos = util.elementos_uniformes("0", n_por_direccion=2)
        elementos += [Elemento("P2Y0", 2, "Y", "columna_ductil", "III", q=0.0, fotos=["h.jpg"])]
        res = evaluar_con(util.inspeccion(elementos=elementos))
        (alerta,) = de_codigo(res.alertas, "r_fuera_de_rango")
        self.assertEqual(alerta.referencia, "piso 2 Y")
        self.assertIn("no se calculó", alerta.mensaje)

    def test_tabla_eta_derivada(self):
        ruta = util.RAIZ_CARE / "tablas" / "derivadas" / "eta_falln_thesis.csv"
        if not ruta.is_file():
            self.skipTest("no hay tabla eta derivada de fall_n")
        tablas = cargar_tablas(eta_alterna=ruta)
        res = evaluar_con(util.inspeccion(), tablas=tablas)
        (alerta,) = de_codigo(res.alertas, "tabla_eta_derivada")
        self.assertEqual((alerta.severidad, alerta.referencia), ("advertencia", "columna_ductil"))
        self.assertIn("no es necesariamente conservadora", alerta.mensaje)
        self.assertNotIn("criterio conservador", alerta.mensaje)
        self.assertEqual(de_codigo(res.alertas, "tipologia_sin_tabla_propia"), [])
        self.assertTrue(res.requiere_segundo_nivel)
        # Con los factores frágiles (tipos sin tabla propia de v0-lab) sigue siendo la alerta informativa.
        elementos = [Elemento(f"M{i}{d}", 1, d, "muro_mamposteria", "I") for i in range(2) for d in ("X", "Y")]
        res = evaluar_con(util.inspeccion(elementos=elementos, edificacion=util.edificacion(sistema="mamposteria_no_reforzada")))
        (alerta,) = de_codigo(res.alertas, "tipologia_sin_tabla_propia")
        self.assertIn("criterio conservador", alerta.mensaje)

    def test_sistema_mixto_y_su_foto_muro_columna(self):
        con_relleno = util.elementos_uniformes("I") + [Elemento("R1", 1, "X", "muro_relleno", "I")]
        res = evaluar_con(util.inspeccion(elementos=con_relleno, edificacion=util.edificacion(sistema="mixto")))
        self.assertEqual([a.severidad for a in de_codigo(res.alertas, "sistema_mixto")], ["advertencia"])
        self.assertEqual(len(de_codigo(res.alertas, "foto_relacion_muro_columna")), 1)
        con_foto = util.inspeccion(elementos=con_relleno, edificacion=util.edificacion(sistema="mixto"),
                                   fotos_generales={"relacion_muro_columna": ["rmc.jpg"]})
        self.assertEqual(de_codigo(evaluar_con(con_foto).alertas, "foto_relacion_muro_columna"), [])
        solo_columnas = evaluar_con(util.inspeccion(edificacion=util.edificacion(sistema="mixto")))
        self.assertEqual(de_codigo(solo_columnas.alertas, "foto_relacion_muro_columna"), [])
        self.assertEqual(de_codigo(evaluar_con(util.inspeccion()).alertas, "sistema_mixto"), [])


if __name__ == "__main__":
    unittest.main()
