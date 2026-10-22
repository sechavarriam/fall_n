# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de la revisión de segundo nivel (precare.revision)."""

from __future__ import annotations

import copy
import unittest
from datetime import timedelta

import tempfile
from pathlib import Path

from precare import plataforma
from precare.decision import evaluar
from precare.modelo import Alerta, Elemento, ElementoNoEstructural, NoEstructural
from precare.revision import (
    CAUSA_REVISION,
    JUSTIFICACION_INFORMATIVA,
    aplicar_concepto,
    motivos_revision,
    plazo_de_la_revision,
    requiere_revision,
    transcurrido,
)
from precare.tablas import cargar_tablas
from tests import util

TABLAS = cargar_tablas()
AHORA = "2026-10-21T08:00:00-05:00"
ZONA = "pacifico_centro"
ORDEN = "ABCD"
CLAVES_REGISTRO = {
    "revisor_id",
    "fecha",
    "categoria_evaluador",
    "categoria_revisor",
    "categoria_final",
    "discrepancia",
    "dentro_de_plazo",
    "concepto",
    "revisor_nombre",
    "revisor_rol",
    "revisor_matricula",
    "revisor_entidad",
    "causa_final",
    "firma_revisor",
    "alertas",
}
REVISOR = util.evaluador(id="REV-01", nombre="Revisor de prueba", rol="revisor", matricula="05202-111111")
EN_PLAZO = "2026-10-21T20:00:00-05:00"


def columnas(clase: str, n: int = 4) -> list[Elemento]:
    return [Elemento(f"C{d}{i}", 1, d, "columna_ductil", clase, fotos=[f"c{d}{i}.jpg"]) for d in ("X", "Y") for i in range(n)]


def ficha(categoria: str, esencial: bool = False, ahora: str = AHORA):
    """Ficha con la categoría pedida, nivel bajo y sin alertas de advertencia.

    Con nivel bajo: clase 0 -> R = 1 (leve, A); II -> 0,75 (moderado, B); III -> 0,50 (severo, C); V -> 0 (colapso, D).
    """
    clase = {"A": "0", "B": "II", "C": "III", "D": "V"}[categoria]
    edif = util.edificacion(uso="educativa" if esencial else "vivienda")
    res = evaluar(util.inspeccion(elementos=columnas(clase), edificacion=edif), TABLAS, niveles={ZONA: "bajo"}, ahora=ahora)
    assert res.categoria == categoria, (categoria, res.categoria)
    return res


class PruebaRequiereRevision(unittest.TestCase):
    def test_c_y_d_siempre(self):
        for cat in "CD":
            with self.subTest(categoria=cat):
                res = ficha(cat)
                self.assertTrue(requiere_revision(res, TABLAS))
                self.assertEqual(motivos_revision(res, TABLAS), [f"categoría {cat}"])

    def test_a_y_b_sin_alertas(self):
        for cat in "AB":
            with self.subTest(categoria=cat):
                res = ficha(cat)
                self.assertEqual({a.severidad for a in res.alertas}, {"informativa"})
                self.assertFalse(requiere_revision(res, TABLAS))
                self.assertEqual(motivos_revision(res, TABLAS), [])

    def test_alertas_de_advertencia_o_bloqueantes(self):
        for cat in "AB":
            for severidad in ("advertencia", "bloqueante"):
                with self.subTest(categoria=cat, severidad=severidad):
                    res = copy.deepcopy(ficha(cat))
                    res.alertas.append(Alerta("prueba", severidad, "Alerta de prueba"))
                    self.assertTrue(requiere_revision(res, TABLAS))

    def test_alertas_informativas_no(self):
        res = copy.deepcopy(ficha("A"))
        res.alertas.append(Alerta("prueba", "informativa", "Alerta de prueba"))
        self.assertFalse(requiere_revision(res, TABLAS))

    def test_parametros_de_las_tablas(self):
        sin_alertas = copy.deepcopy(TABLAS)
        sin_alertas.parametros["revision_segundo_nivel"]["con_alertas"] = False
        res = copy.deepcopy(ficha("A"))
        res.alertas.append(Alerta("prueba", "bloqueante", "Alerta de prueba"))
        self.assertFalse(requiere_revision(res, sin_alertas))
        solo_d = copy.deepcopy(TABLAS)
        solo_d.parametros["revision_segundo_nivel"]["categorias"] = ["D"]
        self.assertFalse(requiere_revision(ficha("C"), solo_d))
        self.assertTrue(requiere_revision(ficha("D"), solo_d))


class PruebaAplicarConcepto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fichas = {cat: ficha(cat) for cat in ORDEN}

    def test_prevalece_la_mas_restrictiva(self):
        for ce in ORDEN:
            for cr in ORDEN:
                with self.subTest(evaluador=ce, revisor=cr):
                    nuevo, reg = aplicar_concepto(self.fichas[ce], REVISOR, cr, "Concepto de prueba", EN_PLAZO, TABLAS)
                    esperada = ORDEN[max(ORDEN.index(ce), ORDEN.index(cr))]
                    self.assertEqual(nuevo.categoria, esperada)
                    self.assertEqual(
                        (reg["categoria_evaluador"], reg["categoria_revisor"], reg["categoria_final"], reg["discrepancia"]),
                        (ce, cr, esperada, ce != cr),
                    )

    def test_copia_emitida_sin_aviso(self):
        res = self.fichas["C"]
        self.assertEqual((res.estado, res.aviso_provisional, res.requiere_segundo_nivel), ("en_revision", True, True))
        antes = res.a_dict()
        nuevo, _ = aplicar_concepto(res, REVISOR, "D", "Daño en columnas del primer piso", EN_PLAZO, TABLAS)
        self.assertEqual(res.a_dict(), antes)  # la ficha original no cambia
        self.assertIsNot(nuevo, res)
        self.assertIsNot(nuevo.alertas, res.alertas)
        self.assertEqual((nuevo.estado, nuevo.aviso_provisional, nuevo.requiere_segundo_nivel), ("emitida", False, True))
        self.assertEqual((nuevo.huella_entrada, nuevo.calculado_en, nuevo.r_min), (res.huella_entrada, res.calculado_en, res.r_min))
        self.assertEqual(len(nuevo.explicacion), len(res.explicacion) + 1)
        self.assertIn("Revisión de segundo nivel", nuevo.explicacion[-1])
        self.assertIn("la fija el concepto del revisor", nuevo.explicacion[-1])

    def test_registro(self):
        _, reg = aplicar_concepto(self.fichas["B"], REVISOR, "B", "  De acuerdo con la ficha.  ", EN_PLAZO, TABLAS)
        self.assertEqual(set(reg), CLAVES_REGISTRO)
        self.assertEqual(reg["revisor_id"], "REV-01")
        self.assertEqual(reg["fecha"], EN_PLAZO)
        self.assertEqual(reg["concepto"], "De acuerdo con la ficha.")
        self.assertIs(reg["discrepancia"], False)
        self.assertIs(reg["dentro_de_plazo"], True)
        self.assertEqual(
            (reg["revisor_nombre"], reg["revisor_rol"], reg["revisor_matricula"], reg["revisor_entidad"]),
            ("Revisor de prueba", "revisor", "05202-111111", "Laboratorio"),
        )
        # Sin cambio de categoría la causa es la del evaluador y la firma no pasa al revisor.
        self.assertEqual((reg["causa_final"], reg["firma_revisor"]), ("R", False))
        # Cada alerta de la ficha (aquí, solo informativas) queda con su justificación.
        self.assertEqual([a["codigo"] for a in reg["alertas"]], [a.codigo for a in self.fichas["B"].alertas])
        self.assertTrue(all(a["resolucion"] == JUSTIFICACION_INFORMATIVA for a in reg["alertas"]))

    def test_plazo_de_24_horas(self):
        res = self.fichas["C"]  # calculada el 2026-10-21 a las 08:00 (UTC-5)
        casos = [
            ("2026-10-21T08:00:00-05:00", True),
            ("2026-10-22T07:59:59-05:00", True),
            ("2026-10-22T08:00:00-05:00", True),  # exactamente 24 h
            ("2026-10-22T08:00:01-05:00", False),
            ("2026-10-22T13:00:00+00:00", True),  # el mismo instante que 08:00 en UTC-5
            ("2026-10-22T13:00:01Z", False),
            ("2026-10-22T08:00:00", True),  # sin zona: se interpreta en la del cálculo
            ("2026-10-22T08:00:01", False),
            ("2026-10-23", False),
        ]
        for fecha, dentro in casos:
            with self.subTest(fecha=fecha):
                nuevo, reg = aplicar_concepto(res, REVISOR, "C", "Concepto de prueba", fecha, TABLAS)
                self.assertIs(reg["dentro_de_plazo"], dentro)
                self.assertEqual("fuera del plazo" in nuevo.explicacion[-1], not dentro)

    def test_plazo_sale_de_las_tablas(self):
        doce = copy.deepcopy(TABLAS)
        doce.parametros["revision_segundo_nivel"]["plazo_horas"] = 12
        trece_horas = "2026-10-21T21:00:00-05:00"
        self.assertTrue(aplicar_concepto(self.fichas["C"], REVISOR, "C", "Concepto", trece_horas, TABLAS)[1]["dentro_de_plazo"])
        self.assertFalse(aplicar_concepto(self.fichas["C"], REVISOR, "C", "Concepto", trece_horas, doce)[1]["dentro_de_plazo"])

    def test_calculo_sin_zona_horaria(self):
        res = ficha("C", ahora="2026-10-21T08:00:00")
        self.assertTrue(aplicar_concepto(res, REVISOR, "C", "Concepto", "2026-10-22T08:00:00-05:00", TABLAS)[1]["dentro_de_plazo"])
        self.assertFalse(aplicar_concepto(res, REVISOR, "C", "Concepto", "2026-10-22T08:00:01-05:00", TABLAS)[1]["dentro_de_plazo"])

    def test_fecha_anterior_o_invalida(self):
        for fecha in ("2026-10-21T07:59:59-05:00", "ayer", "", "22/10/2026"):
            with self.subTest(fecha=fecha):
                with self.assertRaises(ValueError):
                    aplicar_concepto(self.fichas["C"], REVISOR, "C", "Concepto", fecha, TABLAS)

    def test_revisor_sin_matricula_rechazado(self):
        for matricula in (None, "", "   "):
            for rol in ("revisor", "ingeniero"):
                with self.subTest(rol=rol, matricula=matricula):
                    revisor = util.evaluador(id="REV-02", rol=rol, matricula=matricula)
                    with self.assertRaises(ValueError):
                        aplicar_concepto(self.fichas["C"], revisor, "C", "Concepto", EN_PLAZO, TABLAS)

    def test_rol_no_autorizado(self):
        for rol in ("evaluador", "", "tecnico"):
            with self.subTest(rol=rol):
                revisor = util.evaluador(id="REV-03", rol=rol, matricula="05202-222222")
                with self.assertRaises(ValueError):
                    aplicar_concepto(self.fichas["C"], revisor, "C", "Concepto", EN_PLAZO, TABLAS)

    def test_roles_autorizados(self):
        for rol in ("revisor", "ingeniero", "Revisor"):
            with self.subTest(rol=rol):
                revisor = util.evaluador(id="REV-04", rol=rol, matricula="05202-333333")
                nuevo, reg = aplicar_concepto(self.fichas["C"], revisor, "C", "Concepto", EN_PLAZO, TABLAS)
                self.assertEqual((nuevo.estado, reg["revisor_id"]), ("emitida", "REV-04"))

    def test_categoria_del_revisor(self):
        for cat in ("E", "", None, "AB"):
            with self.subTest(categoria=cat):
                with self.assertRaises(ValueError):
                    aplicar_concepto(self.fichas["C"], REVISOR, cat, "Concepto", EN_PLAZO, TABLAS)
        nuevo, reg = aplicar_concepto(self.fichas["B"], REVISOR, " c ", "Concepto", EN_PLAZO, TABLAS)
        self.assertEqual((reg["categoria_revisor"], nuevo.categoria), ("C", "C"))

    def test_concepto_vacio(self):
        for concepto in ("", "   ", None):
            with self.subTest(concepto=concepto):
                with self.assertRaises(ValueError):
                    aplicar_concepto(self.fichas["C"], REVISOR, "C", concepto, EN_PLAZO, TABLAS)

    def test_prioridad_tras_la_revision(self):
        casos = [
            # (categoría del evaluador, esencial, categoría del revisor, prioridad esperada)
            ("B", True, "C", "alta"),  # media -> alta (C esencial)
            ("B", False, "C", "media"),  # baja -> media (C no esencial)
            ("C", False, "D", "alta"),
            ("B", False, "B", "baja"),  # sin cambio de categoría
            # Desde A el uso no se puede deducir (A es baja en los dos casos): se toma la prioridad más alta.
            ("A", False, "C", "alta"),
            ("A", False, "B", "media"),
        ]
        for ce, esencial, cr, esperada in casos:
            with self.subTest(evaluador=ce, esencial=esencial, revisor=cr):
                nuevo, _ = aplicar_concepto(ficha(ce, esencial=esencial), REVISOR, cr, "Concepto", EN_PLAZO, TABLAS)
                self.assertEqual(nuevo.prioridad, esperada)

    def test_revisor_mas_restrictivo_con_causa_no_estructural(self):
        insp = util.inspeccion(elementos=columnas("0"), no_estructural=NoEstructural(gas_o_electrico=True))
        res = evaluar(insp, TABLAS, niveles={ZONA: "bajo"}, ahora=AHORA)
        self.assertEqual((res.categoria, res.causa), ("C", "no_estructural"))
        nuevo, _ = aplicar_concepto(res, REVISOR, "D", "Fisuras en la losa no registradas", EN_PLAZO, TABLAS)
        self.assertEqual(nuevo.categoria, "D")
        self.assertIn("ya no basta", nuevo.explicacion[-1])

    def test_flujo_completo(self):
        # Ficha A con un nudo de clase IV (advertencia): va a revisión, sin aviso provisional (A).
        elementos = columnas("0") + [Elemento("N1", 1, "X", "nudo", "IV", fotos=["n.jpg"])]
        res = evaluar(util.inspeccion(elementos=elementos), TABLAS, niveles={ZONA: "bajo"}, ahora=AHORA)
        self.assertEqual((res.categoria, res.estado, res.aviso_provisional), ("A", "en_revision", False))
        nuevo, reg = aplicar_concepto(res, REVISOR, "B", "El nudo exige restringir el uso del piso 1", EN_PLAZO, TABLAS)
        self.assertEqual((nuevo.categoria, nuevo.estado, nuevo.prioridad), ("B", "emitida", "media"))
        self.assertTrue(reg["discrepancia"])


class PruebaTranscurrido(unittest.TestCase):
    def test_zonas_horarias(self):
        self.assertEqual(transcurrido("2026-10-21T08:00:00-05:00", "2026-10-21T13:00:00+00:00"), timedelta(0))
        self.assertEqual(transcurrido("2026-10-21T08:00:00", "2026-10-21T09:30:00-05:00"), timedelta(hours=1, minutes=30))
        self.assertEqual(transcurrido("2026-10-21T08:00:00-05:00", "2026-10-21T07:00:00"), timedelta(hours=-1))
        with self.assertRaises(ValueError):
            transcurrido("no es fecha", "2026-10-21")



class PruebaFechaSinHora(unittest.TestCase):
    """Una revisión con fecha AAAA-MM-DD se decide igual que en la plataforma: por día y hasta el final del día."""

    def test_mismo_dia_que_el_calculo(self):
        res = ficha("C", ahora="2026-10-21T10:00:00-05:00")
        nuevo, reg = aplicar_concepto(res, REVISOR, "C", "Conforme", "2026-10-21", TABLAS)
        # Final del 21 de octubre: 23:59:59 - 10:00 = 13 h 59 min 59 s, dentro de 24 h.
        self.assertIs(reg["dentro_de_plazo"], True)
        self.assertEqual(nuevo.estado, "emitida")

    def test_dia_siguiente_y_anterior(self):
        res = ficha("C", ahora="2026-10-21T10:00:00-05:00")
        # Final del 22: 37 h 59 min 59 s después del cálculo: fuera de plazo (lado seguro).
        self.assertIs(aplicar_concepto(res, REVISOR, "C", "Conforme", "2026-10-22", TABLAS)[1]["dentro_de_plazo"], False)
        with self.assertRaisesRegex(ValueError, "anterior al cálculo"):
            aplicar_concepto(res, REVISOR, "C", "Conforme", "2026-10-20", TABLAS)
        delta, dentro = plazo_de_la_revision("2026-10-21T10:00:00-05:00", "2026-10-21", 24)
        self.assertEqual((delta, dentro), (timedelta(hours=13, minutes=59, seconds=59), True))

    def test_igual_que_la_plataforma(self):
        """La misma revisión da el mismo «dentro del plazo» en revision.py y en plataforma.registrar_revision."""
        for fecha in ("2026-10-21", "2026-10-22", "2026-10-21T23:00:00-05:00", "2026-10-22T09:59:59-05:00"):
            with self.subTest(fecha=fecha), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                insp = util.inspeccion(elementos=columnas("III"))
                res = evaluar(insp, TABLAS, niveles={ZONA: "bajo"}, ahora="2026-10-21T10:00:00-05:00")
                _, reg = aplicar_concepto(res, REVISOR, "C", "Conforme", fecha, TABLAS)
                conn = plataforma.abrir(Path(tmp) / "b.sqlite")
                try:
                    plataforma.registrar_evento(conn, "SGC-20260810", "2026-08-10", 7.4)
                    ids = plataforma.registrar_evaluacion(conn, insp, res, tablas=TABLAS)
                    sin_plazo = {k: v for k, v in reg.items() if k != "dentro_de_plazo"}
                    plataforma.registrar_revision(conn, ids["ficha_id"], sin_plazo, revisor=REVISOR)
                    dentro_plataforma = conn.execute("SELECT dentro_de_plazo FROM revision_segundo_nivel").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(bool(dentro_plataforma), reg["dentro_de_plazo"])


class PruebaCausaYFirmaTrasLaRevision(unittest.TestCase):
    def test_el_revisor_sube_una_ficha_b_no_estructural_a_c(self):
        # R = 1 (A), riesgo de caída aislable (B): B por lo no estructural, con medida que vuelve a A.
        ne = NoEstructural(
            elementos=[ElementoNoEstructural("antepecho_parapeto", "moderado", True, ["a.jpg"])],
            riesgo_caida=True, area_aislable=True, nivel="moderado", medida_inmediata="Retirar el antepecho suelto",
        )
        res = evaluar(util.inspeccion(elementos=columnas("0"), no_estructural=ne), TABLAS, niveles={ZONA: "bajo"}, ahora=AHORA)
        self.assertEqual((res.categoria, res.causa), ("B", "no_estructural"))
        self.assertIn("vuelve a A", res.medida_inmediata)
        nuevo, reg = aplicar_concepto(res, REVISOR, "C", "El antepecho no se puede aislar sin cerrar la salida", EN_PLAZO, TABLAS)
        self.assertEqual((nuevo.categoria, nuevo.causa, nuevo.medida_inmediata), ("C", CAUSA_REVISION, ""))
        self.assertEqual(reg["causa_final"], CAUSA_REVISION)
        self.assertIn("queda sin efecto", nuevo.explicacion[-1])
        # Los datos del cálculo se conservan.
        self.assertEqual((nuevo.categoria_r, nuevo.categoria_no_estructural), ("A", "B"))

    def test_el_revisor_sube_una_ficha_c_a_d(self):
        res = ficha("C")
        nuevo, reg = aplicar_concepto(res, REVISOR, "D", "Pandeo de barras en dos columnas", EN_PLAZO, TABLAS)
        self.assertEqual((nuevo.categoria, nuevo.causa, reg["causa_final"]), ("D", CAUSA_REVISION, CAUSA_REVISION))
        # Si el revisor no sube la categoría, la causa se mantiene.
        igual, reg_igual = aplicar_concepto(res, REVISOR, "C", "Conforme", EN_PLAZO, TABLAS)
        self.assertEqual((igual.causa, reg_igual["causa_final"]), ("R", "R"))

    def test_la_firma_pasa_al_revisor_si_quien_inspecciono_no_es_ingeniero(self):
        evaluador = util.evaluador(id="EV-X", rol="evaluador", matricula=None)
        res = evaluar(util.inspeccion(elementos=columnas("0"), evaluador=evaluador), TABLAS, niveles={ZONA: "bajo"}, ahora=AHORA)
        self.assertIn("ingeniero_sin_matricula", [a.codigo for a in res.alertas])
        self.assertEqual(res.estado, "en_revision")
        ingeniera = util.evaluador(id="REV-ING", nombre="Ingeniera revisora", rol="ingeniero", matricula="LAB-0999")
        nuevo, reg = aplicar_concepto(res, ingeniera, "A", "Fotografías verificadas; firmo la ficha", EN_PLAZO, TABLAS)
        self.assertIs(reg["firma_revisor"], True)
        self.assertEqual(nuevo.estado, "emitida")
        resolucion = {a["codigo"]: a["resolucion"] for a in reg["alertas"]}["ingeniero_sin_matricula"]
        self.assertIn("Ingeniera revisora", resolucion)
        self.assertIn("LAB-0999", resolucion)
        self.assertIn("Firma la ficha el (la) revisor(a)", nuevo.explicacion[-1])

    def test_resolucion_de_cada_alerta(self):
        # Una columna de clase V en el piso crítico con categoría A: alerta bloqueante; el revisor sube a C.
        elementos = columnas("0", n=19) + [Elemento("CV", 1, "X", "columna_ductil", "V", fotos=["v.jpg"])]  # X: R = 19/20 = 0,95
        res = evaluar(util.inspeccion(elementos=elementos), TABLAS, niveles={ZONA: "bajo"}, ahora=AHORA)
        codigos = [a.codigo for a in res.alertas]
        self.assertIn("clase_incompatible_categoria", codigos)
        _, reg = aplicar_concepto(res, REVISOR, "C", "Columna aplastada: apuntalar", EN_PLAZO, TABLAS)
        self.assertEqual([a["codigo"] for a in reg["alertas"]], codigos)
        resoluciones = {a["codigo"]: a["resolucion"] for a in reg["alertas"]}
        self.assertTrue(resoluciones["clase_incompatible_categoria"].startswith("Resuelta: la categoría final es C"))
        self.assertTrue(resoluciones["r_fuera_de_rango"].startswith("Justificada en el concepto"))
        self.assertEqual(resoluciones["q_por_defecto"], JUSTIFICACION_INFORMATIVA)


if __name__ == "__main__":
    unittest.main()
