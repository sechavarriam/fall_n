# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de la ficha técnica, el informe para los ocupantes y el aviso provisional.

Los ``Resultado`` se arman a mano (no se llama a ``decision``): los valores de R
se calculan aparte con la tabla eta de v0-lab, por ejemplo cuatro columnas
dúctiles de clase II dan R = 4·0,75/4 = 0,750 y dos de clase I con dos de
clase II dan (2·0,95 + 2·0,75)/4 = 0,850.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import unicodedata
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import precare
from precare import documentos as doc
from precare.modelo import (
    CONDICIONES_PREVALENTES,
    NOMBRE_CATEGORIA,
    SISTEMAS,
    USOS,
    Alerta,
    CondicionPrevalente,
    Elemento,
    ElementoNoEstructural,
    NoEstructural,
    Resultado,
    ResultadoPiso,
)
from precare.tablas import cargar_tablas
from tests import util

TABLAS = cargar_tablas()
HAY_XELATEX = doc.encontrar_xelatex() is not None
HAY_PDFTOTEXT = doc.encontrar_pdftotext() is not None
CALCULADO_EN = "2026-10-21T10:00:00-05:00"
VENCE = "2026-10-22 10:00 (UTC-05:00)"  # CALCULADO_EN + 24 h
NOMBRE_RARO = 'Edificio_#1 & 50% $ ~ ^ \\ {x} Quibdó-Ñ "comillas" \'apóstrofo\' --guion [corchete] <menor> |barra|'
MEDIDA = "Retirar el tanque elevado suelto y aislar el andén norte"


def normalizar(texto: str) -> str:
    """Texto comparable: NFKC (ligaduras y espacios no separables) y espacios colapsados."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", texto)).strip()


def elementos_caso() -> list[Elemento]:
    """Piso 1: X con 4 columnas dúctiles II (R = 0,750); Y con 2 de I y 2 de II (R = 0,850)."""
    lista = [Elemento(id=f"P1X{i}", piso=1, direccion="X", tipo="columna_ductil", clase="II", fotos=[f"x{i}.jpg"]) for i in range(4)]
    lista += [
        Elemento(id=f"P1Y{i}", piso=1, direccion="Y", tipo="columna_ductil", clase=c, fotos=[f"y{i}.jpg"])
        for i, c in enumerate(("I", "I", "II", "II"))
    ]
    return lista


def resultado_para(insp, **cambios) -> Resultado:
    """Resultado base: R = 0,750 (moderado), nivel medio → B por R, vivienda → prioridad baja."""
    base = dict(
        inspeccion_id=insp.id,
        edificacion_id=insp.edificacion.id,
        r_min=0.75,
        piso_critico=1,
        direccion_critica="X",
        r_por_piso=[ResultadoPiso(1, "X", 0.75, 4, 4.0), ResultadoPiso(1, "Y", 0.85, 4, 4.0)],
        banda="moderado",
        nivel_replicas="medio",
        categoria_r="B",
        categoria_prevalentes=None,
        categoria_no_estructural=None,
        categoria="B",
        causa="R",
        prioridad="baja",
        medida_inmediata="",
        alertas=[],
        requiere_segundo_nivel=False,
        aviso_provisional=False,
        estado="emitida",
        version_protocolo=precare.VERSION_PROTOCOLO,
        version_tablas=TABLAS.version,
        calculado_en=CALCULADO_EN,
        huella_entrada=insp.huella(),
        explicacion=[
            "R mínimo 0,750 en el piso 1, dirección X: banda moderado.",
            "Nivel de réplicas medio: categoría B por R.",
        ],
    )
    base.update(cambios)
    return Resultado(**base)


def caso_b():
    insp = util.inspeccion(elementos=elementos_caso())
    return insp, resultado_para(insp)


def caso_c_prevalente(nombre: str = NOMBRE_RARO, ident: str = "INS-TEST-0001"):
    """Escalera dañada (C) prevalece sobre R (B); con alertas → revisión pendiente y aviso."""
    insp = util.inspeccion(
        id=ident,
        elementos=elementos_caso(),
        edificacion=util.edificacion(nombre=nombre),
        prevalentes=[CondicionPrevalente("escaleras_salidas", "C", "Escalera principal con fisuras_graves", ["esc.jpg"])],
        no_estructural=NoEstructural(nivel="moderado"),
    )
    res = resultado_para(
        insp,
        categoria_prevalentes="C",
        categoria_no_estructural="B",
        categoria="C",
        causa="prevalente",
        prioridad="media",
        alertas=[
            Alerta("r_fuera_de_rango", "advertencia", "R alto para el daño registrado (50% & más)", "coherencia #3"),
            Alerta("q_por_defecto", "informativa", "Se usaron los pesos Q por defecto"),
        ],
        requiere_segundo_nivel=True,
        aviso_provisional=True,
        estado="en_revision",
    )
    return insp, res


def caso_c_no_estructural():
    """Todo clase I (R = 0,950, leve → A), pero riesgo de caída no aislable → C por lo no estructural."""
    insp = util.inspeccion(
        elementos=util.elementos_uniformes("I"),
        no_estructural=NoEstructural(
            elementos=[ElementoNoEstructural("tanque_elevado", "severo", True, ["t.jpg"])],
            riesgo_caida=True,
            area_aislable=False,
            nivel="severo",
            medida_inmediata=MEDIDA,
        ),
    )
    res = resultado_para(
        insp,
        r_min=0.95,
        r_por_piso=[ResultadoPiso(1, "X", 0.95, 4, 4.0), ResultadoPiso(1, "Y", 0.95, 4, 4.0)],
        banda="leve",
        categoria_r="A",
        categoria_no_estructural="C",
        categoria="C",
        causa="no_estructural",
        prioridad="media",
        medida_inmediata=MEDIDA,
        requiere_segundo_nivel=True,
        aviso_provisional=True,
        estado="en_revision",
    )
    return insp, res


def caso_d():
    """Colapso parcial (D) con todas las condiciones que prevalecen y todo lo no estructural."""
    prevalentes = [CondicionPrevalente(c, "D" if c == "colapso_parcial" else "C", f"Descripción {c}") for c in CONDICIONES_PREVALENTES]
    insp = util.inspeccion(
        elementos=util.elementos_uniformes("IV", n_por_direccion=6),
        prevalentes=prevalentes,
        no_estructural=NoEstructural(
            elementos=[ElementoNoEstructural("fachada", "severo", True), ElementoNoEstructural("cielo_raso", "moderado", True)],
            riesgo_caida=True,
            gas_o_electrico=True,
            nivel="severo",
            perdida_servicios=True,
        ),
        edificacion=util.edificacion(nombre="Institución Educativa de prueba del laboratorio", uso="educativa"),
    )
    res = resultado_para(
        insp,
        r_min=0.10,
        r_por_piso=[ResultadoPiso(1, "X", 0.10, 6, 6.0), ResultadoPiso(1, "Y", 0.10, 6, 6.0)],
        banda="severo",
        nivel_replicas="alto",
        categoria_r="D",
        categoria_prevalentes="D",
        categoria_no_estructural="C",
        categoria="D",
        causa="prevalente",
        prioridad="alta",
        requiere_segundo_nivel=True,
        aviso_provisional=True,
        estado="en_revision",
    )
    return insp, res


def generar_tex(funcion, insp, res) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        salida = funcion(insp, res, TABLAS, tmp, compilar=False)
        return salida["tex"].read_text(encoding="utf-8")


class PruebaEscaparLatex(unittest.TestCase):
    def test_caracteres_especiales(self):
        esperados = {
            "_": r"\_",
            "%": r"\%",
            "&": r"\&",
            "#": r"\#",
            "$": r"\$",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
            "\\": r"\textbackslash{}",
            "{": r"\{",
            "}": r"\}",
        }
        for caracter, esperado in esperados.items():
            with self.subTest(caracter=caracter):
                self.assertEqual(doc.escapar_latex(caracter), esperado)

    def test_texto_mixto(self):
        self.assertEqual(doc.escapar_latex("50% de A_B & C#1 $2"), r"50\% de A\_B \& C\#1 \$2")

    def test_un_comando_del_usuario_queda_inerte(self):
        self.assertEqual(doc.escapar_latex(r"\input{x}"), r"\textbackslash{}input\{x\}")

    def test_tildes_y_enie_se_conservan(self):
        texto = "Quibdó, Nariño, Medellín: áéíóú ÁÉÍÓÚ ü ñ Ñ ¿pregunta? ¡sí!"
        self.assertEqual(doc.escapar_latex(texto), texto)

    def test_tilde_descompuesta_se_compone(self):
        self.assertEqual(doc.escapar_latex("Quibdo\u0301"), "Quibdó")

    def test_corchetes_comillas_angulos_y_guiones(self):
        self.assertEqual(doc.escapar_latex("[x]"), "{[}x{]}")
        self.assertEqual(doc.escapar_latex('"a"'), r"\textquotedbl{}a\textquotedbl{}")
        self.assertEqual(doc.escapar_latex("<b>"), r"\textless{}b\textgreater{}")
        self.assertEqual(doc.escapar_latex("a--b---c"), "a-{}-b-{}-{}-c")
        self.assertEqual(doc.escapar_latex("pre-CaRe"), "pre-CaRe")

    def test_saltos_y_control(self):
        self.assertEqual(doc.escapar_latex("a\nb"), "a b")
        self.assertEqual(doc.escapar_latex("a\r\n\n\nb", saltos=True), r"a\newline{}b")
        self.assertEqual(doc.escapar_latex("a\x07b\u00adc"), "abc")
        self.assertEqual(doc.escapar_latex(None), "")
        self.assertEqual(doc.escapar_latex(3), "3")

    def test_sustitucion_en_una_pasada(self):
        # Un valor que parece marcador no se vuelve a reemplazar.
        self.assertEqual(doc.rellenar_plantilla("<<A>> y <<B>>", {"A": "<<B>>", "B": "b"}), "<<B>> y b")
        # Y el escape convierte los ángulos del usuario en texto.
        self.assertNotIn("<<", doc.escapar_latex("<<CATEGORIA>>"))

    def test_falta_un_marcador(self):
        with self.assertRaisesRegex(KeyError, "C"):
            doc.rellenar_plantilla("<<A>> <<C>>", {"A": "a"})


class PruebaPlantillas(unittest.TestCase):
    def test_aviso_de_laboratorio_en_la_cabecera(self):
        for tipo in doc.TIPOS_DOCUMENTO:
            with self.subTest(tipo=tipo):
                plantilla = doc.cargar_plantilla(tipo)
                self.assertIn("\\fancyhead[C]{\\avisolaboratorio}", plantilla)
                self.assertIn("<<AVISO_LABORATORIO>>", plantilla)
                self.assertIn("\\fancypagestyle{plain}{\\estilopagina}", plantilla)
                self.assertIn("\\setdefaultlanguage{spanish}", plantilla)

    def test_los_valores_cubren_los_marcadores(self):
        insp, res = caso_c_prevalente()
        funciones = {"ficha": doc.valores_ficha, "informe": doc.valores_informe, "aviso": doc.valores_aviso}
        for tipo, funcion in funciones.items():
            with self.subTest(tipo=tipo):
                faltan = doc.marcadores(doc.cargar_plantilla(tipo)) - set(funcion(insp, res, TABLAS))
                self.assertEqual(faltan, set())

    def test_texto_de_la_categoria_contrasta(self):
        # La letra de la categoría sobre su color cumple 4,5:1 (WCAG AA).
        for categoria, fondo in doc.COLOR_CATEGORIA.items():
            with self.subTest(categoria=categoria):
                self.assertGreaterEqual(doc.contraste(fondo, doc.color_texto_sobre(fondo)), 4.5)


class PruebaBandaPerdida(unittest.TestCase):
    def test_bordes(self):
        casos = [
            (1.0, "leve"),
            (0.80, "leve"),
            (math.nextafter(0.80, 0.0), "moderada"),
            (0.70, "moderada"),
            (0.60, "moderada"),
            (math.nextafter(0.60, 0.0), "importante"),
            (0.0, "importante"),
            (None, None),
        ]
        for r, esperada in casos:
            with self.subTest(r=r):
                self.assertEqual(doc.banda_perdida(r), esperada)

    def test_rangos(self):
        self.assertEqual(doc.rango_perdida("leve"), "hasta un 20\u00a0% de la capacidad original")
        self.assertEqual(doc.rango_perdida("moderada"), "entre un 20\u00a0% y un 40\u00a0% de la capacidad original")
        self.assertEqual(doc.rango_perdida("importante"), "más de un 40\u00a0% de la capacidad original")

    def test_incertidumbre_cerca_de_un_borde(self):
        casos = [(0.82, "moderada"), (0.80, "moderada"), (0.78, "leve"), (0.62, "importante"), (0.58, "moderada"), (0.70, None), (0.90, None), (0.0, None), (None, None)]
        for r, vecina in casos:
            with self.subTest(r=r):
                self.assertEqual(doc.banda_perdida_vecina(r), vecina)
        self.assertIn("«moderada»", doc.texto_incertidumbre(0.82))
        self.assertNotIn("límite", doc.texto_incertidumbre(0.70))
        self.assertIn("inspección visual", doc.texto_incertidumbre(0.70))
        self.assertIn("como mínimo C", doc.texto_incertidumbre(None))

    def test_el_informe_usa_la_banda_correcta_en_los_bordes(self):
        patron = re.compile(r"Pérdida estimada de capacidad para resistir sismos: \\textbf\{([^}]*)\}")
        casos = [
            (0.80, "leve"),
            (math.nextafter(0.80, 0.0), "moderada"),
            (0.60, "moderada"),
            (math.nextafter(0.60, 0.0), "importante"),
            (None, "no estimada"),
        ]
        insp = util.inspeccion(elementos=elementos_caso())
        for r, esperada in casos:
            with self.subTest(r=r):
                res = resultado_para(insp, r_min=r, banda=TABLAS.banda(r) if r is not None else "sin_r")
                encontrado = patron.search(generar_tex(doc.generar_informe, insp, res))
                self.assertIsNotNone(encontrado)
                self.assertEqual(encontrado.group(1), esperada)


class PruebaFicha(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.insp, cls.res = caso_c_prevalente()
        cls.tex = generar_tex(doc.generar_ficha, cls.insp, cls.res)
        cls.insp_ne, cls.res_ne = caso_c_no_estructural()
        cls.tex_ne = generar_tex(doc.generar_ficha, cls.insp_ne, cls.res_ne)

    def assertContiene(self, *fragmentos: str) -> None:
        for fragmento in fragmentos:
            self.assertIn(fragmento, self.tex)

    def test_identificacion(self):
        e = self.insp.edificacion
        self.assertContiene(
            "1. Identificación",
            e.id,
            doc.escapar_latex(e.nombre),
            "Quibdó (27001)",
            "Chocó",
            self.insp.id,
            "SGC-20260810",
            "pacifico\\_centro",
            "5,68220° N; 76,63810° O",
        )

    def test_tipologia(self):
        self.assertContiene(
            "2. Tipología",
            SISTEMAS["portico_cr"],
            doc.escapar_latex("CR+CIP/LFM/HBET:3"),
            USOS["vivienda"] + " (esencial: no)",
            "NSR-98",
        )

    def test_tabla_de_r_por_piso_y_direccion(self):
        self.assertIn("\\textbf{1} & \\textbf{X} & \\textbf{4} & \\textbf{4} & \\textbf{0,750} & \\textbf{moderado} & \\textbf{piso crítico}", self.tex)
        self.assertIn("1 & Y & 4 & 4 & 0,850 & ligero &  \\\\", self.tex)

    def test_piso_critico_banda_y_nivel(self):
        self.assertContiene(
            "\\campo{Piso crítico} & \\textbf{1}",
            "\\campo{Dirección crítica} & \\textbf{X}",
            "\\campo{R mínimo} & \\textbf{0,750}",
            doc.escapar_latex("moderado (0,60 ≤ R < 0,80)"),
            "\\campo{Nivel de réplicas} & \\textbf{medio}",
            "\\campo{Categoría por R} & \\textbf{B}",
        )

    def test_condiciones_que_prevalecen_y_no_estructural(self):
        self.assertContiene(
            doc.escapar_latex(CONDICIONES_PREVALENTES["escaleras_salidas"]) + " (escaleras\\_salidas)",
            "Escalera principal con fisuras\\_graves",
            "Categoría por condiciones que prevalecen: \\textbf{C}",
            "5. Daño no estructural",
            "\\campo{Nivel global} & moderado",
            "Categoría por daño no estructural: \\textbf{B}",
        )

    def test_categoria_prioridad_y_causa(self):
        self.assertContiene(
            "Categoría C: " + NOMBRE_CATEGORIA["C"],
            "Prioridad: \\textbf{media}",
            "Causa: \\textbf{condición que prevalece sobre R}",
            "Estado de la ficha: \\textbf{en revisión de segundo nivel (provisional)}",
        )

    def test_medida_inmediata(self):
        # Solo cuando la causa es no estructural; con la nota de que la vuelta a A no es automática.
        self.assertIn("\\textbf{Medida inmediata:} No aplica", self.tex)
        self.assertIn("\\textbf{Medida inmediata:} " + doc.escapar_latex(MEDIDA), self.tex_ne)
        self.assertIn("La vuelta a la categoría A no es automática", self.tex_ne)

    def test_alertas(self):
        self.assertContiene(
            "Advertencia & R alto para el daño registrado (50\\% \\& más)",
            "\\texttt{r\\_fuera\\_de\\_rango}",
            "Referencia: coherencia \\#3",
            "Informativa & Se usaron los pesos Q por defecto",
            "Cada alerta se resuelve o se justifica antes de la firma.",
        )
        # La advertencia va antes que la informativa.
        self.assertLess(self.tex.index("r\\_fuera\\_de\\_rango"), self.tex.index("q\\_por\\_defecto"))

    def test_estado_de_la_revision(self):
        self.assertContiene(
            "8. Revisión de segundo nivel",
            "Requiere revisión de segundo nivel: sí. Estado: pendiente.",
            f"vence el {VENCE}",
            "Aviso provisional: sí, de no ocupación",
            "PROVISIONAL: pendiente de la revisión de segundo nivel",
        )

    def test_firma_versiones_y_huella(self):
        ev = self.insp.evaluador
        self.assertContiene(
            "\\textbf{" + ev.nombre + "}",
            "Matrícula profesional: " + ev.matricula,
            "\\campo{Versión del protocolo} & " + doc.escapar_latex(precare.VERSION_PROTOCOLO),
            "\\campo{Versión de las tablas} & " + doc.escapar_latex(TABLAS.version),
            "\\campo{Versión del formulario} & 2026102101",
            "pre-CaRe " + precare.__version__,
            self.insp.huella(),
            "La decisión final la toma la autoridad competente",
        )
        self.assertEqual(len(self.res.huella_entrada), 64)

    def test_aviso_de_laboratorio_y_sin_marcadores(self):
        self.assertIn(doc.escapar_latex(precare.AVISO_LABORATORIO), self.tex)
        self.assertIsNone(re.search(r"<<[A-Z_]+>>", self.tex))

    def test_sin_r(self):
        insp = util.inspeccion(elementos=[Elemento("N1", 1, "X", "nudo", "II", ["n.jpg"])])
        res = resultado_para(insp, r_min=None, piso_critico=None, direccion_critica=None, r_por_piso=[], banda="sin_r", categoria_r="C", categoria="C")
        tex = generar_tex(doc.generar_ficha, insp, res)
        self.assertIn("No hay elementos con peso para calcular R.", tex)
        self.assertIn("\\campo{R mínimo} & \\textbf{—}", tex)
        self.assertIn("sin R (no hay elementos con peso)", tex)

    def test_la_ficha_d_conserva_el_texto_del_dt(self):
        insp, res = caso_d()
        self.assertIn("estudio de demolición o refuerzo", generar_tex(doc.generar_ficha, insp, res))

    def test_resultado_de_otra_inspeccion(self):
        insp, res = caso_b()
        with self.assertRaises(ValueError):
            doc.valores_ficha(insp, replace(res, inspeccion_id="OTRA"), TABLAS)
        with self.assertRaises(ValueError):
            doc.valores_ficha(insp, replace(res, categoria="E"), TABLAS)


class PruebaInforme(unittest.TestCase):
    def test_requisitos_del_dt(self):
        insp, res = caso_c_prevalente(nombre="Bloque de prueba")
        tex = generar_tex(doc.generar_informe, insp, res)
        for fragmento in (
            "¿Qué se inspeccionó?",
            "Se revisaron uno a uno 8 elementos",
            "¿Qué daño se encontró?",
            "6 con fisuras visibles (clase II); 2 con fisuras muy finas (clase I)",
            "hay daño grave en escaleras o salidas",
            "¿Qué categoría se recomienda y por qué?",
            "Categoría C: " + NOMBRE_CATEGORIA["C"],
            "por sí sola fija la categoría",
            "El nivel de réplicas que el equipo técnico fijó para la zona es medio.",
            "Pérdida estimada de capacidad para resistir sismos: \\textbf{moderada} (entre un 20",
            "Es una estimación aproximada",
            "cerca del límite con la banda «leve»",
            "¿Qué debe pasar antes de volver a ocuparla?",
            "apuntalarla",
            "¿Qué hacer y a quién acudir?",
            "oficina de gestión del riesgo de desastres de Quibdó",
            "Validez de este informe",
            "Pierde vigencia si ocurre un sismo fuerte o si aparecen grietas nuevas",
            insp.evaluador.nombre + " · matrícula profesional " + insp.evaluador.matricula,
            "Versión del protocolo: v0-lab (tablas " + TABLAS.version,
            "¿Es provisional?: sí, porque el protocolo v0-lab todavía no está validado",
            "Revisión de segundo nivel: pendiente (plazo máximo de 24 horas",
            f"(hasta el {VENCE})",
            "La decisión final sobre la ocupación la toma la autoridad competente",
            "no es un certificado de habitabilidad",
        ):
            with self.subTest(fragmento=fragmento):
                self.assertIn(fragmento, tex)
        self.assertIn(doc.escapar_latex(precare.AVISO_LABORATORIO), tex)

    def test_no_califica_ni_certifica_ni_estima_costos_ni_recomienda_demoler(self):
        for nombre, caso in (("B", caso_b), ("C prevalente", caso_c_prevalente), ("C no estructural", caso_c_no_estructural), ("D", caso_d)):
            insp, res = caso()
            for estado in ("en_revision", "emitida"):
                with self.subTest(caso=nombre, estado=estado):
                    texto = generar_tex(doc.generar_informe, insp, replace(res, estado=estado)).lower()
                    self.assertIsNone(re.search(r"\b(in)?segur[oa]s?\b", texto))
                    self.assertIsNone(re.search(r"\bcostos?\b|\bprecios?\b|\bpresupuesto", texto))
                    self.assertNotIn("demol", texto)
                    # «habitabilidad» solo aparece para decir que no es un certificado.
                    self.assertEqual(texto.count("habitabilidad"), texto.count("no es un certificado de habitabilidad"))
                    self.assertEqual(texto.count("vulnerabilidad"), texto.count("ni un concepto de vulnerabilidad"))

    def test_sin_datos_personales(self):
        insp = util.inspeccion(
            elementos=[
                Elemento("P1X0", 1, "X", "columna_ductil", "III", ["IMG_casa_maria.jpg"], "Vive allí la señora María Gómez"),
                Elemento("P1Y0", 1, "Y", "columna_ductil", "I"),
            ],
            evaluador=util.evaluador(id="CC-1037000000"),
            observaciones="Propietaria María Gómez, cédula 1037654321, celular 3001234567",
            fotos_generales={"fachada": ["IMG_fachada_familia.jpg"]},
        )
        res = resultado_para(insp, r_por_piso=[ResultadoPiso(1, "X", 0.5, 1, 1.0), ResultadoPiso(1, "Y", 0.95, 1, 1.0)], r_min=0.5, banda="severo")
        texto = generar_tex(doc.generar_informe, insp, res)
        for dato in ("María", "Gómez", "1037654321", "3001234567", "CC-1037000000", "IMG", "casa\\_maria", "5,68220", "76,63810", "5.6822", "76.6381"):
            with self.subTest(dato=dato):
                self.assertNotIn(dato, texto)

    def test_provisional_por_el_protocolo_y_revision_aparte(self):
        """Todo resultado v0 es provisional (DT); el estado de la revisión de segundo nivel va aparte."""
        insp, res = caso_c_prevalente(nombre="Bloque de prueba")
        en_revision = generar_tex(doc.generar_informe, insp, res)
        emitida = generar_tex(doc.generar_informe, insp, replace(res, estado="emitida", aviso_provisional=False))
        self.assertIn("PROVISIONAL: pendiente de la revisión de segundo nivel", en_revision)
        self.assertIn("Mientras tanto rige el aviso provisional de no ocupación.", en_revision)
        self.assertNotIn("PROVISIONAL", emitida)  # ya no hay revisión pendiente
        self.assertNotIn("aviso provisional", emitida)
        for tex in (en_revision, emitida):
            self.assertIn("¿Es provisional?: sí, porque el protocolo v0-lab todavía no está validado.", tex)
        self.assertIn("Revisión de segundo nivel: pendiente", en_revision)
        self.assertIn("Revisión de segundo nivel: hecha (registrada en la plataforma).", emitida)
        sin_revision = generar_tex(doc.generar_informe, *caso_b())
        self.assertIn("Revisión de segundo nivel: no requerida.", sin_revision)
        self.assertIn("¿Es provisional?: sí", sin_revision)
        # La ficha emitida también lleva la marca de resultado provisional.
        ficha = generar_tex(doc.generar_ficha, *caso_b())
        self.assertIn("Resultado: \\textbf{provisional: protocolo v0-lab sin validar", ficha)

    def test_la_categoria_d_no_recomienda_demoler(self):
        insp, res = caso_d()
        texto = generar_tex(doc.generar_informe, insp, res)
        self.assertIn("No ocupe la edificación.", texto)
        self.assertIn("estudio técnico detallado definirá la intervención", texto)
        self.assertIn("el servicio debe cortarse antes de volver a ocuparla", texto)
        self.assertIn("Condiciones graves:", texto)
        self.assertNotIn("demol", texto.lower())

    def test_medida_inmediata_y_vuelta_no_automatica(self):
        insp, res = caso_c_no_estructural()
        texto = generar_tex(doc.generar_informe, insp, res)
        self.assertIn("Como la causa es solo no estructural, basta con la medida inmediata indicada.", texto)
        self.assertIn("Medida inmediata indicada: " + doc.escapar_latex(MEDIDA), texto)
        self.assertIn("(no es automático)", texto)
        self.assertIn("Pérdida estimada de capacidad para resistir sismos: \\textbf{leve} (hasta un 20", texto)

    def test_uso_esencial_con_nivel_alto(self):
        insp = util.inspeccion(elementos=elementos_caso(), edificacion=util.edificacion(uso="educativa"))
        res = resultado_para(insp, nivel_replicas="alto", categoria_r="C", categoria="C", prioridad="alta")
        texto = generar_tex(doc.generar_informe, insp, res)
        self.assertIn("Por tratarse de una sede educativa y con un nivel de réplicas alto, la categoría sube un nivel.", texto)


class PruebaAvisoProvisional(unittest.TestCase):
    def test_cuando_corresponde(self):
        insp, base = caso_b()
        casos = [
            ("A", "emitida", False, False),
            ("B", "emitida", False, False),  # B sin alertas: no hay revisión pendiente
            ("B", "en_revision", True, True),
            ("C", "en_revision", True, True),
            ("D", "en_revision", True, True),
            ("C", "emitida", False, False),  # ya revisada
            ("C", "en_revision", False, False),  # el resultado no lo pide
            ("A", "en_revision", True, False),  # A nunca lleva aviso
        ]
        for categoria, estado, pide, esperado in casos:
            with self.subTest(categoria=categoria, estado=estado, pide=pide):
                res = replace(base, categoria=categoria, estado=estado, aviso_provisional=pide)
                self.assertEqual(doc.aviso_corresponde(res, TABLAS), esperado)

    def test_no_escribe_nada_si_no_corresponde(self):
        insp, res = caso_b()
        with tempfile.TemporaryDirectory() as tmp:
            salida = doc.generar_aviso(insp, res, TABLAS, tmp, compilar=True)
            self.assertIsNone(salida["tex"])
            self.assertIsNone(salida["pdf"])
            self.assertIn("No corresponde", salida["motivo"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_no_ocupar_para_c_y_d(self):
        for caso in (caso_c_prevalente, caso_d):
            insp, res = caso()
            with self.subTest(categoria=res.categoria):
                tex = generar_tex(doc.generar_aviso, insp, res)
                self.assertIn("AVISO PROVISIONAL", tex)
                self.assertIn("\\color{textocategoria}NO OCUPAR}", tex)
                self.assertIn(f"Categoría {res.categoria}: {NOMBRE_CATEGORIA[res.categoria]}", tex)
                self.assertIn(f"(hasta el {VENCE})", tex)
                self.assertIn(doc.escapar_latex(precare.AVISO_LABORATORIO), tex)
                self.assertNotIn("USO RESTRINGIDO", tex)

    def test_uso_restringido_para_b_con_medida(self):
        insp, res = caso_c_no_estructural()
        res = replace(res, categoria="B", categoria_no_estructural="B")
        tex = generar_tex(doc.generar_aviso, insp, res)
        self.assertIn("\\color{textocategoria}USO RESTRINGIDO}", tex)
        self.assertIn("\\textbf{Medida inmediata:} " + doc.escapar_latex(MEDIDA), tex)
        self.assertNotIn("NO OCUPAR", tex)


class PruebaSinXelatex(unittest.TestCase):
    def test_sin_xelatex_no_hay_pdf(self):
        insp, res = caso_b()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(doc, "encontrar_xelatex", return_value=None):
            salida = doc.generar_ficha(insp, res, TABLAS, tmp, compilar=True)
            self.assertTrue(salida["tex"].is_file())
            self.assertIsNone(salida["pdf"])
            self.assertIsNone(salida["sha256_pdf"])
            self.assertEqual(salida["sha256_tex"], doc.sha256_archivo(salida["tex"]))
            self.assertIsNone(doc.compilar_pdf(salida["tex"]))

    def test_variable_de_entorno_que_no_existe(self):
        with mock.patch.dict(os.environ, {"PRECARE_XELATEX": str(Path(tempfile.gettempdir()) / "no_existe" / "xelatex.exe")}):
            self.assertIsNone(doc.encontrar_xelatex())

    def test_nombre_de_archivo_seguro(self):
        self.assertEqual(doc.nombre_archivo_seguro("INS 2026/10:21 ñ"), "INS_2026_10_21_n")
        self.assertEqual(doc.nombre_archivo_seguro("///"), "sin_id")


@unittest.skipUnless(HAY_XELATEX and HAY_PDFTOTEXT, "requiere xelatex y pdftotext")
class PruebaCompilacion(unittest.TestCase):
    """Compilación real a PDF y texto extraído con pdftotext."""

    @classmethod
    def setUpClass(cls):
        base = doc.base_temporal_corta()
        if base is None:
            raise unittest.SkipTest("el entorno no ofrece un directorio temporal corto: XeLaTeX no compila rutas largas")
        cls.tmp = Path(tempfile.mkdtemp(prefix="precare_doc_", dir=base))
        # Identificador de inspección con la forma de ODK (uuid de 41 caracteres) y con «ff» para las ligaduras.
        cls.insp, cls.res = caso_c_prevalente(ident="uuid:e724d744-3d40-5131-975b-0cc334d9ffb7")
        cls.docs = doc.generar_documentos(cls.insp, cls.res, TABLAS, cls.tmp, compilar=True)
        cls.textos = {}
        for tipo, salida in cls.docs.items():
            if salida["pdf"] is not None:
                cls.textos[tipo] = doc.extraer_texto_pdf(salida["pdf"])
        insp_d, res_d = caso_d()
        cls.informe_d = doc.generar_informe(insp_d, res_d, TABLAS, cls.tmp / "d", compilar=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def paginas(texto: str) -> list[str]:
        return [p for p in texto.split("\f") if p.strip()]

    def test_los_tres_pdf_existen_y_coinciden_con_su_huella(self):
        for tipo, salida in self.docs.items():
            with self.subTest(tipo=tipo):
                self.assertIsNotNone(salida["pdf"])
                self.assertTrue(salida["pdf"].is_file())
                self.assertEqual(salida["pdf"].read_bytes()[:5], b"%PDF-")
                self.assertEqual(salida["sha256_pdf"], doc.sha256_archivo(salida["pdf"]))
                self.assertFalse(salida["tex"].with_suffix(".aux").exists())

    def test_texto_con_la_categoria_y_el_aviso(self):
        categoria = f"Categoría C: {NOMBRE_CATEGORIA['C']}"
        aviso = normalizar(precare.AVISO_LABORATORIO)
        for tipo in ("ficha", "informe", "aviso"):
            with self.subTest(tipo=tipo):
                texto = normalizar(self.textos[tipo])
                self.assertIn(categoria, texto)
                self.assertIn(aviso, texto)
        self.assertIn("NO OCUPAR", normalizar(self.textos["aviso"]))
        self.assertIn("AVISO PROVISIONAL", normalizar(self.textos["aviso"]))

    def test_aviso_de_laboratorio_en_cada_pagina(self):
        aviso = normalizar(precare.AVISO_LABORATORIO)
        paginas_ficha = self.paginas(self.textos["ficha"])
        self.assertGreaterEqual(len(paginas_ficha), 2)  # la prueba recorre varias páginas
        for tipo, texto in self.textos.items():
            for n, pagina in enumerate(self.paginas(texto), start=1):
                with self.subTest(tipo=tipo, pagina=n):
                    self.assertIn(aviso, normalizar(pagina))

    def test_caracteres_especiales_llegan_intactos_al_pdf(self):
        for tipo in ("ficha", "informe", "aviso"):
            with self.subTest(tipo=tipo):
                self.assertIn(normalizar(NOMBRE_RARO), normalizar(self.textos[tipo]))

    def test_informe_de_una_o_dos_paginas(self):
        for salida in (self.docs["informe"], self.informe_d):
            with self.subTest(pdf=salida["pdf"].name if salida["pdf"] else None):
                self.assertIsNotNone(salida["pdf"])
                paginas = self.paginas(doc.extraer_texto_pdf(salida["pdf"]))
                self.assertIn(len(paginas), (1, 2))

    def test_el_informe_compilado_no_tiene_palabras_prohibidas(self):
        texto = normalizar(doc.extraer_texto_pdf(self.informe_d["pdf"])).lower()
        self.assertIsNone(re.search(r"\b(in)?segur[oa]s?\b", texto))
        self.assertNotIn("demol", texto)
        self.assertIsNone(re.search(r"\bcostos?\b", texto))
        self.assertIn("pérdida estimada de capacidad para resistir sismos: importante", texto)

    def test_sin_glifos_faltantes_ni_desbordes(self):
        # Se compila una copia en otro directorio: el PDF compartido por las demás pruebas no se toca.
        for tipo in ("ficha", "informe", "aviso"):
            with self.subTest(tipo=tipo):
                copia_dir = self.tmp / f"log_{tipo}"
                copia_dir.mkdir(exist_ok=True)
                copia = copia_dir / self.docs[tipo]["tex"].name
                shutil.copyfile(self.docs[tipo]["tex"], copia)
                self.assertIsNotNone(doc.compilar_pdf(copia, conservar_log=True))
                log = copia.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                self.assertNotIn("Missing character", log)
                # El identificador de la inspección (41 caracteres) y el pie no se salen de su caja.
                self.assertNotIn("Overfull \\hbox", log)

    def test_pdf_reproducible(self):
        """Con SOURCE_DATE_EPOCH, dos compilaciones del mismo .tex dan el mismo PDF byte a byte."""
        tex = self.tmp / "reproducible" / self.docs["ficha"]["tex"].name
        tex.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.docs["ficha"]["tex"], tex)
        huellas = []
        for _ in range(2):
            pdf = doc.compilar_pdf(tex, instante=CALCULADO_EN)
            self.assertIsNotNone(pdf)
            huellas.append(doc.sha256_archivo(pdf))
        self.assertEqual(huellas[0], huellas[1])
        self.assertEqual(self.docs["ficha"]["sha256_pdf"], huellas[0])  # generar_ficha usa calculado_en

    def test_texto_de_un_pdf_con_ruta_larga(self):
        profundo = self.tmp / "largo"
        while len(str(profundo.resolve())) < 240:
            profundo = profundo / "directorio_con_nombre_largo"
        destino = profundo / "informe_uuid_7e78ba39-090c-5cff-98cd-c787433f2eac.pdf"
        try:
            profundo.mkdir(parents=True)
            shutil.copyfile(self.docs["informe"]["pdf"], destino)
        except OSError:
            self.skipTest("el sistema no permite crear rutas de más de 260 caracteres")
        self.assertGreater(len(str(destino.resolve())), 260)
        texto = doc.extraer_texto_pdf(destino)
        self.assertIsNotNone(texto)
        self.assertEqual(self.paginas(texto), self.paginas(self.textos["informe"]))
        self.assertIn(normalizar(precare.AVISO_LABORATORIO), normalizar(texto))
        # El reporte de la campaña cuenta las páginas con la misma lectura: la ruta larga ya no da None.
        from precare import pipeline

        self.assertEqual(pipeline._paginas_pdf(destino), len(self.paginas(self.textos["informe"])))
        self.assertEqual(pipeline._faltan_textos([{"pdf": "a.pdf", "paginas": 2}, {"pdf": "b.pdf", "paginas": None}, None]),
                         ["b.pdf"])

    def test_identificadores_buscables_en_el_texto(self):
        # Sin ligaduras comunes, el identificador copiado del PDF es el mismo (antes «ffb» salía como una ligadura).
        texto = normalizar(self.textos["ficha"])
        self.assertIn(self.insp.id, texto)
        self.assertIn(self.insp.huella(), texto)



REVISOR_REGISTRO = {
    "revisor_id": "REV-LAB-03",
    "fecha": "2026-10-21T15:20:00-05:00",
    "categoria_evaluador": "A",
    "categoria_revisor": "A",
    "categoria_final": "A",
    "discrepancia": False,
    "dentro_de_plazo": True,
    "concepto": "Se verificaron las fotografías; la ingeniera revisora firma la ficha. Contacto: Rosa Mena 3105551234",
    "revisor_nombre": "Ingeniera revisora de laboratorio 03 (ficticia)",
    "revisor_rol": "ingeniero",
    "revisor_matricula": "LAB-0103",
    "revisor_entidad": "Laboratorio pre-CaRe",
    "causa_final": "R",
    "firma_revisor": True,
}


def caso_sin_matricula():
    # A con la alerta bloqueante ingeniero_sin_matricula, en revisión.
    insp = util.inspeccion(elementos=elementos_caso(), evaluador=util.evaluador(nombre="Evaluador de campo", rol="evaluador", matricula=None))
    res = resultado_para(
        insp,
        r_min=0.95, r_por_piso=[ResultadoPiso(1, "X", 0.95, 4, 4.0), ResultadoPiso(1, "Y", 0.95, 4, 4.0)], banda="leve",
        categoria_r="A", categoria="A",
        alertas=[Alerta("ingeniero_sin_matricula", "bloqueante", "La ficha debe firmarla un ingeniero con matrícula"),
                 Alerta("q_por_defecto", "informativa", "Q por defecto")],
        requiere_segundo_nivel=True, estado="en_revision",
    )
    return insp, res


class PruebaFichaRevisada(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.insp, cls.res = caso_sin_matricula()
        cls.revision = dict(REVISOR_REGISTRO, alertas=[
            {"codigo": "ingeniero_sin_matricula", "severidad": "bloqueante",
             "resolucion": "Resuelta: firma la ficha Ingeniera revisora de laboratorio 03 (ficticia), matrícula LAB-0103."},
            {"codigo": "q_por_defecto", "severidad": "informativa", "resolucion": "Informativa: queda registrada."},
        ])
        cls.emitida = replace(cls.res, estado="emitida", explicacion=cls.res.explicacion + ["Revisión de segundo nivel: conforme."])
        with tempfile.TemporaryDirectory() as tmp:
            cls.ficha = doc.generar_ficha(cls.insp, cls.emitida, TABLAS, tmp, compilar=False, revision=cls.revision)["tex"].read_text(encoding="utf-8")
            cls.informe = doc.generar_informe(cls.insp, cls.emitida, TABLAS, tmp, compilar=False, revision=cls.revision)["tex"].read_text(encoding="utf-8")
            cls.pendiente = doc.generar_ficha(cls.insp, cls.res, TABLAS, tmp, compilar=False)["tex"].read_text(encoding="utf-8")

    def test_firma_el_revisor_con_su_matricula(self):
        self.assertIn("\\textbf{Ingeniera revisora de laboratorio 03 (ficticia)} & Fecha y hora de la firma", self.ficha)
        self.assertIn("Matrícula profesional: LAB-0103", self.ficha)
        self.assertNotIn("Matrícula profesional: no registrada", self.ficha)
        self.assertIn("Hizo la inspección Evaluador de campo", self.ficha)
        self.assertIn("Ingeniera revisora de laboratorio 03 (ficticia) · matrícula profesional LAB-0103", self.informe)
        self.assertIn("por eso firma el (la) revisor(a) de segundo nivel", self.informe)

    def test_bloque_del_revisor_y_resolucion_de_las_alertas(self):
        for fragmento in ("Concepto escrito del revisor:", "Se verificaron las fotografías", "\\campo{Matrícula profesional} & LAB-0103",
                          "Resolución: Resuelta: firma la ficha", "Las alertas quedaron resueltas o justificadas"):
            with self.subTest(fragmento=fragmento):
                self.assertIn(fragmento, self.ficha)
        self.assertNotIn("no puede firmarse", self.ficha)
        self.assertNotIn("3105551234", self.ficha)  # el concepto del revisor también se depura
        self.assertIn("Revisión de segundo nivel: hecha el 21 de octubre de 2026 por Ingeniera revisora", self.informe)
        self.assertIn("Revisión de segundo nivel (prevalece sobre lo anterior):", self.ficha)

    def test_mientras_esta_pendiente(self):
        self.assertIn("no puede firmarse mientras no se resuelvan en la revisión de segundo nivel", self.pendiente)
        self.assertIn("la ficha no puede firmarse hasta la revisión de segundo nivel", self.pendiente)

    def test_emitida_con_bloqueantes_sin_revision_es_un_error(self):
        with self.assertRaisesRegex(ValueError, "alertas bloqueantes"):
            doc.valores_ficha(self.insp, self.emitida, TABLAS)
        with self.assertRaisesRegex(ValueError, "alertas bloqueantes"):
            doc.valores_informe(self.insp, self.emitida, TABLAS)


class PruebaTextosCorregidos(unittest.TestCase):
    def test_causa_del_revisor_en_el_por_que(self):
        insp, res = caso_b()
        revisada = replace(res, categoria="C", causa="revision_segundo_nivel", prioridad="media",
                           explicacion=res.explicacion + ["Revisión de segundo nivel: el revisor sube a C."])
        registro = dict(REVISOR_REGISTRO, categoria_evaluador="B", categoria_revisor="C", categoria_final="C", discrepancia=True,
                        firma_revisor=False, concepto="Sin la fotografía muro-columna no se descarta la interacción del relleno.")
        texto = generar_tex(lambda i, r, t, d, compilar: doc.generar_informe(i, r, t, d, compilar, revision=registro), insp, revisada)
        self.assertIn("La categoría la fijó la revisión de segundo nivel", texto)
        self.assertIn("«Sin la fotografía muro-columna no se descarta la interacción del relleno»", texto)
        self.assertNotIn("La categoría resulta del daño encontrado", texto)
        ficha = generar_tex(lambda i, r, t, d, compilar: doc.generar_ficha(i, r, t, d, compilar, revision=registro), insp, revisada)
        self.assertIn("Causa: \\textbf{concepto del revisor de segundo nivel}", ficha)

    def test_vuelta_a_b_y_no_a_la_ocupacion_normal(self):
        insp, res = caso_c_no_estructural()
        # R = 0,75 (B) y riesgo de caída no aislable (C): la medida devuelve la edificación a B.
        res = replace(res, r_min=0.75, banda="moderado", categoria_r="B",
                      medida_inmediata=MEDIDA + ". Aplicada y verificada la medida, la categoría vuelve a B (Ocupación restringida).")
        informe = generar_tex(doc.generar_informe, insp, res)
        ficha = generar_tex(doc.generar_ficha, insp, res)
        self.assertNotIn("solo no estructural", informe)
        self.assertNotIn("volver a la ocupación normal (no es automático)", informe)
        self.assertIn("la edificación sigue en la categoría B (ocupación restringida)", informe)
        self.assertIn("el daño en la estructura da por sí solo la categoría B", informe)
        self.assertNotIn("La vuelta a la categoría A", ficha)
        self.assertIn("vuelve a B (Ocupación restringida)", ficha)

    def test_empate_r_y_no_estructural_muestra_las_medidas(self):
        insp = util.inspeccion(
            elementos=elementos_caso(),
            no_estructural=NoEstructural(riesgo_caida=True, area_aislable=True, nivel="moderado", fotos=["n.jpg"],
                                         medida_inmediata="Retirar el antepecho suelto"),
        )
        res = resultado_para(insp, categoria_no_estructural="B")  # B por R y B por lo no estructural: causa R
        ficha = generar_tex(doc.generar_ficha, insp, res)
        informe = generar_tex(doc.generar_informe, insp, res)
        self.assertIn("exige además estas medidas", ficha)
        self.assertIn("Aislar el área de caída", ficha)
        self.assertIn("Además, por los elementos que no sostienen la edificación: Aislar el área de caída", informe)
        self.assertIn("Retirar el antepecho suelto", informe)
        self.assertNotIn("No aplica", ficha)

    def test_textos_libres_sin_datos_personales(self):
        medida = "Cerrar el gas; Propietaria: María Gómez, celular 310 555 1234, CC 1.234.567.890"
        insp = util.inspeccion(
            elementos=util.elementos_uniformes("I"),
            edificacion=util.edificacion(nombre="Casa, contacto: Pedro Ruiz 3105551234"),
            no_estructural=NoEstructural(gas_o_electrico=True, medida_inmediata=medida),
        )
        res = resultado_para(insp, r_min=0.95, banda="leve", categoria_r="A", categoria_no_estructural="C", categoria="C",
                             causa="no_estructural", prioridad="media", medida_inmediata="Cortar el gas. " + medida,
                             requiere_segundo_nivel=True, aviso_provisional=True, estado="en_revision")
        for funcion in (doc.generar_informe, doc.generar_aviso, doc.generar_ficha):
            texto = generar_tex(funcion, insp, res)
            for dato in ("María Gómez", "310 555 1234", "1.234.567.890", "Pedro Ruiz", "3105551234"):
                with self.subTest(documento=funcion.__name__, dato=dato):
                    self.assertNotIn(dato, texto)
            self.assertIn(doc.escapar_latex("[dato personal omitido]"), texto)

    def test_zona_sin_nivel(self):
        insp = util.inspeccion(elementos=elementos_caso(), zona_replicas="")
        res = resultado_para(insp, nivel_replicas="alto",
                             alertas=[Alerta("zona_sin_nivel", "advertencia", "La inspección no indica zona de réplicas")],
                             requiere_segundo_nivel=True, aviso_provisional=True, estado="en_revision", categoria_r="C", categoria="C",
                             prioridad="media")
        informe = generar_tex(doc.generar_informe, insp, res)
        ficha = generar_tex(doc.generar_ficha, insp, res)
        self.assertIn("La edificación no tiene una zona de réplicas asignada: por precaución se usó el nivel alto", informe)
        self.assertNotIn("que el equipo técnico fijó para la zona", informe)
        self.assertIn("(zona sin asignar)", ficha)
        self.assertIn("\\campo{Zona de réplicas} & sin asignar", ficha)

    def test_tipos_de_elemento_y_etiquetas_en_lenguaje_claro(self):
        paneles = [Elemento(f"P{i}{d}", 1, d, "panel_madera", "I") for i in range(4) for d in ("X", "Y")]
        insp = util.inspeccion(
            elementos=paneles, edificacion=util.edificacion(sistema="madera"),
            no_estructural=NoEstructural(elementos=[ElementoNoEstructural("antepecho_parapeto", "moderado", True, ["a.jpg"]),
                                                    ElementoNoEstructural("ventaneria", "leve", False)], riesgo_caida=True,
                                         area_aislable=True, nivel="moderado", fotos=["n.jpg"]),
        )
        res = resultado_para(insp, r_min=0.95, banda="leve", categoria_r="A", categoria="A", prioridad="baja")
        informe = generar_tex(doc.generar_informe, insp, res)
        self.assertIn("Se revisaron uno a uno 8 elementos que sostienen la edificación (paneles de madera o bahareque)", informe)
        self.assertNotIn("columnas, muros y nudos", informe)
        ficha = generar_tex(doc.generar_ficha, insp, res)
        self.assertIn("Antepecho, parapeto, cornisa o balcón: daño moderado, con riesgo de caída (1 foto)", ficha)
        self.assertIn("Ventanería o vidrios: daño leve (0 fotos)", ficha)
        self.assertNotIn("1 fotos", ficha)

    def test_la_categoria_b_no_remite_a_indicaciones_que_no_existen(self):
        insp, res = caso_b()
        informe = generar_tex(doc.generar_informe, insp, res)
        self.assertNotIn("que el evaluador señaló", informe)
        self.assertNotIn("medida inmediata indicada", informe)
        self.assertIn("Hay que reparar el daño con asesoría técnica y hacer un seguimiento técnico.", informe)
        aviso = generar_tex(doc.generar_aviso, insp, replace(res, requiere_segundo_nivel=True, aviso_provisional=True, estado="en_revision"))
        self.assertNotIn("señaladas por el evaluador", aviso)


class PruebaEntornoDeCompilacion(unittest.TestCase):
    def test_base_temporal_corta_y_sin_base(self):
        base = doc.base_temporal_corta()
        if base is not None:
            self.assertLessEqual(len(str(base)) + doc.MARGEN_DIRECTORIO_TEMPORAL, doc.LIMITE_RUTA_COMPILACION)
        with mock.patch.object(doc, "base_temporal_corta", return_value=None):
            with doc.directorio_temporal_corto() as tmp:
                self.assertIsNone(tmp)

    def test_temp_muy_largo_usa_otra_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            largo = Path(tmp)
            while len(str(largo)) < 230:
                largo = largo / "temporal_con_un_nombre_muy_largo"
            try:
                largo.mkdir(parents=True)
            except OSError:
                self.skipTest("el sistema no permite rutas tan largas")
            with mock.patch.object(tempfile, "gettempdir", return_value=str(largo)):
                base = doc.base_temporal_corta()
            self.assertTrue(base is None or len(str(base)) < 200)

    def test_entorno_reproducible(self):
        entorno = doc.entorno_reproducible("2026-10-21T10:00:00-05:00")
        self.assertEqual(entorno["SOURCE_DATE_EPOCH"], "1792594800")  # 2026-10-21 15:00 UTC
        self.assertEqual(entorno["FORCE_SOURCE_DATE"], "1")
        self.assertEqual(doc.entorno_reproducible("2026-10-21")["SOURCE_DATE_EPOCH"], "1792558800")  # 05:00 UTC
        self.assertIsNone(doc.entorno_reproducible(None))
        self.assertIsNone(doc.entorno_reproducible("no es fecha"))


if __name__ == "__main__":
    unittest.main()
