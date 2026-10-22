# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas del formulario XLSForm/XForm de pre-CaRe v0-lab (``precare.formulario``)."""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import json
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from precare import AVISO_LABORATORIO
from precare import formulario as F
from precare.modelo import (
    CLASES,
    CONDICIONES_PREVALENTES,
    DIRECCIONES,
    EPOCAS,
    NIVELES_NO_ESTRUCTURAL,
    NOMBRE_CATEGORIA,
    SISTEMAS,
    TIPOS_ELEMENTO,
    USOS,
)
from tests.util import RAIZ_CARE

try:  # módulo de otro componente del integrador; sin él, la prueba cruzada se salta
    from precare import coherencia
except ImportError:
    coherencia = None  # type: ignore[assignment]

HAY_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
HAY_PYXFORM = importlib.util.find_spec("pyxform") is not None
PYXFORM_PUBLICADO = "4.5.0"
"""Versión de pyxform con que se generó formulario/care_v0lab.xml (care/requirements-opcionales.txt)."""

XLSX_PUBLICADO = RAIZ_CARE / "formulario" / "care_v0lab.xlsx"
XML_PUBLICADO = RAIZ_CARE / "formulario" / "care_v0lab.xml"
TABLAS = RAIZ_CARE / "tablas" / "v0-lab"

XF = "{http://www.w3.org/2002/xforms}"
HTML = "{http://www.w3.org/1999/xhtml}"
ORX = "{http://openrosa.org/xforms}"

# Brief, sección 4: municipios (DIVIPOLA del DANE) y coordenadas de sus cabeceras.
MUNICIPIOS_BRIEF: dict[str, tuple[str, float, float]] = {
    "27660": ("San José del Palmar", 4.896954, -76.234227),
    "27361": ("Istmina", 5.153946, -76.68518),
    "27001": ("Quibdó", 5.682166, -76.638144),
    "27250": ("El Litoral del San Juan", 4.259564, -77.363702),
    "52250": ("El Charco", 2.479688, -78.110217),
    "52079": ("Barbacoas", 1.671733, -78.13765),
    "52835": ("San Andrés de Tumaco", 1.807399, -78.764073),
    "05001": ("Medellín", 6.246631, -75.581775),
}
DEPARTAMENTOS_DIVIPOLA = {"05": "Antioquia", "27": "Chocó", "52": "Nariño"}

# Tipo de dato del XForm para cada tipo de pregunta XLSForm (especificación ODK XForms).
TIPO_XFORM = {
    "text": "string",
    "select_one": "string",
    "select_multiple": "string",
    "integer": "int",
    "decimal": "decimal",
    "date": "date",
    "geopoint": "geopoint",
    "image": "binary",
    "start": "dateTime",
    "end": "dateTime",
    "note": "string",
}

# Lista de opciones que debe usar cada pregunta de selección.
LISTA_DE_CADA_SELECCION = {
    "rol": "roles",
    "departamento": "departamentos",
    "municipio": "municipios",
    "uso": "usos",
    "sistema": "sistemas",
    "epoca": "epocas",
    "zona_replicas": "zonas",
    "hay_prevalentes": "si_no",
    "prevalente_codigo": "condiciones_prevalentes",
    "prevalente_categoria": "categorias_prevalentes",
    "direccion": "direcciones",
    "tipo": "tipos_elemento",
    "clase": "clases",
    "ne_tipo": "tipos_no_estructural",
    "ne_nivel_elemento": "niveles_no_estructural",
    "ne_riesgo_caida_elemento": "si_no",
    "ne_riesgo_caida": "si_no",
    "ne_area_aislable": "si_no",
    "ne_gas_electrico": "si_no",
    "ne_nivel": "niveles_no_estructural",
    "ne_servicios": "servicios",
}


def _clases_con_foto_esperadas() -> set[str]:
    """Clases desde ``clase_min_foto`` de parametros.json (control de coherencia)."""
    parametros = json.loads((TABLAS / "parametros.json").read_text(encoding="utf-8"))
    minima = parametros["coherencia"]["clase_min_foto"]
    return set(CLASES[CLASES.index(minima):])


def _evaluar_disyuncion(expresion: str, campo: str, valor: str) -> bool:
    """Evalúa «${campo} = 'a' or ${campo} = 'b' ...» para un valor (falla si la forma es otra)."""
    terminos = expresion.split(" or ")
    patron = re.compile(r"^\$\{" + re.escape(campo) + r"\} = '([^']*)'$")
    literales = []
    for t in terminos:
        m = patron.match(t.strip())
        if m is None:
            raise AssertionError(f"Término inesperado en la expresión: {t!r}")
        literales.append(m.group(1))
    return valor in literales


def _filas_spec(filas: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{k: v for k, v in f.items() if v} for f in filas]


def _filas_hoja(hoja) -> tuple[list[str], list[dict[str, str]]]:
    filas = list(hoja.iter_rows(values_only=True))
    cabecera = [c for c in filas[0] if c is not None]
    datos = []
    for fila in filas[1:]:
        d = {cabecera[j]: v for j, v in enumerate(fila[: len(cabecera)]) if v not in (None, "")}
        if d:
            datos.append(d)
    return cabecera, datos


def _xform(ruta: Path) -> ET.Element:
    return ET.parse(ruta).getroot()


def _binds(raiz: ET.Element) -> dict[str, dict[str, str]]:
    modelo = raiz.find(f"{HTML}head/{XF}model")
    assert modelo is not None
    return {b.attrib["nodeset"]: dict(b.attrib) for b in modelo.findall(f"{XF}bind")}


def _instancias(raiz: ET.Element) -> dict[str | None, ET.Element]:
    modelo = raiz.find(f"{HTML}head/{XF}model")
    assert modelo is not None
    return {i.attrib.get("id"): i for i in modelo.findall(f"{XF}instance")}


class TestEspecificacion(unittest.TestCase):
    def test_identificacion_y_version(self) -> None:
        self.assertEqual(F.FORM_ID, "care_v0lab")
        self.assertEqual(F.VERSION_FORMULARIO, "2026102101")
        self.assertEqual(F.SETTINGS["form_id"], "care_v0lab")
        self.assertEqual(F.SETTINGS["version"], "2026102101")
        self.assertIn("laboratorio", F.SETTINGS["form_title"])

    def test_aviso_de_laboratorio_al_inicio(self) -> None:
        notas = [f for f in F.SURVEY if f["type"] == "note"]
        self.assertEqual(notas[0]["name"], "aviso_laboratorio")
        self.assertEqual(notas[0]["label"], AVISO_LABORATORIO)

    def test_nombres_unicos_y_bloques_cerrados(self) -> None:
        nombres = [f["name"] for f in F.SURVEY if f.get("name")]
        self.assertEqual(len(nombres), len(set(nombres)))
        self.assertEqual(len(F.campos()), len(nombres))
        abre = sum(f["type"] in ("begin_group", "begin_repeat") for f in F.SURVEY)
        cierra = sum(f["type"] in ("end_group", "end_repeat") for f in F.SURVEY)
        self.assertEqual(abre, cierra)

    def test_cada_seleccion_usa_su_lista(self) -> None:
        campos = F.campos()
        selecciones = {n: c for n, c in campos.items() if c["tipo"] in ("select_one", "select_multiple")}
        self.assertEqual(set(selecciones), set(LISTA_DE_CADA_SELECCION))
        for nombre, lista in LISTA_DE_CADA_SELECCION.items():
            with self.subTest(campo=nombre):
                self.assertEqual(selecciones[nombre]["lista"], lista)
                # Las opciones de cada pregunta son las filas de su lista en la hoja choices.
                filas = [f["name"] for f in F.CHOICES if f["list_name"] == lista]
                self.assertEqual(list(selecciones[nombre]["opciones"]), filas)
        self.assertEqual(campos["ne_servicios"]["tipo"], "select_multiple")
        # Toda lista declarada se usa y toda fila de choices pertenece a una lista declarada.
        self.assertEqual(set(F.LISTAS), set(LISTA_DE_CADA_SELECCION.values()))
        self.assertEqual({f["list_name"] for f in F.CHOICES}, set(F.LISTAS))

    def test_listas_coinciden_con_vocabularios_del_modelo(self) -> None:
        vocabularios: dict[str, dict[str, str]] = {
            "usos": USOS,
            "sistemas": SISTEMAS,
            "epocas": EPOCAS,
            "tipos_elemento": TIPOS_ELEMENTO,
            "condiciones_prevalentes": CONDICIONES_PREVALENTES,
        }
        for lista, vocabulario in vocabularios.items():
            with self.subTest(lista=lista):
                filas = [f for f in F.CHOICES if f["list_name"] == lista]
                self.assertEqual([f["name"] for f in filas], list(vocabulario))
                self.assertEqual([f["label"] for f in filas], list(vocabulario.values()))
        ordenadas = {"clases": CLASES, "niveles_no_estructural": NIVELES_NO_ESTRUCTURAL, "direcciones": DIRECCIONES}
        for lista, codigos in ordenadas.items():
            with self.subTest(lista=lista):
                self.assertEqual(tuple(f["name"] for f in F.CHOICES if f["list_name"] == lista), codigos)
        self.assertEqual(F.opciones("clases"), ("0", "I", "II", "III", "IV", "V"))
        categorias = [f for f in F.CHOICES if f["list_name"] == "categorias_prevalentes"]
        self.assertEqual([f["name"] for f in categorias], ["C", "D"])
        for f in categorias:
            self.assertIn(NOMBRE_CATEGORIA[f["name"]], f["label"])

    def test_municipios_con_codigos_divipola(self) -> None:
        self.assertEqual(set(F.MUNICIPIOS), set(MUNICIPIOS_BRIEF))
        self.assertEqual(F.DEPARTAMENTOS, DEPARTAMENTOS_DIVIPOLA)
        for codigo, (nombre, lat, lon) in MUNICIPIOS_BRIEF.items():
            with self.subTest(divipola=codigo):
                m = F.MUNICIPIOS[codigo]
                self.assertRegex(codigo, r"^\d{5}$")
                self.assertEqual(m.divipola, codigo)
                self.assertEqual(m.nombre, nombre)
                self.assertEqual(m.departamento, codigo[:2])
                self.assertAlmostEqual(m.lat, lat, places=6)
                self.assertAlmostEqual(m.lon, lon, places=6)
        filas = {f["name"]: f for f in F.CHOICES if f["list_name"] == "municipios"}
        self.assertEqual(set(filas), set(MUNICIPIOS_BRIEF))
        for codigo, fila in filas.items():
            with self.subTest(fila=codigo):
                self.assertEqual(fila["departamento"], codigo[:2])
                self.assertIn(codigo, fila["label"])
        self.assertEqual(F.campos()["municipio"]["filtro"], "departamento = ${departamento}")

    def test_zonas_coinciden_con_la_tabla_de_replicas(self) -> None:
        with (TABLAS / "zonas_replicas.csv").open(encoding="utf-8", newline="") as fh:
            zonas = list(csv.DictReader(fh))
        self.assertEqual({z["zona_id"]: z["nombre"] for z in zonas}, F.ZONAS)
        for z in zonas:
            with self.subTest(zona=z["zona_id"]):
                esperados = {c for c in z["municipios_divipola"].split(";") if c}
                del_formulario = {c for c, m in F.MUNICIPIOS.items() if m.zona == z["zona_id"]}
                self.assertEqual(del_formulario, esperados)
        self.assertEqual({c for c, m in F.MUNICIPIOS.items() if not m.zona}, {"05001"})
        fila = next(f for f in F.SURVEY if f.get("name") == "zona_replicas")
        self.assertEqual(fila["trigger"], "${municipio}")
        self.assertEqual(fila["calculation"], "instance('municipios')/root/item[name = ${municipio}]/zona")

    def test_foto_del_elemento_obligatoria_desde_clase_II(self) -> None:
        foto = F.campos()["foto"]
        self.assertEqual(foto["tipo"], "image")
        self.assertEqual(foto["repeticion"], "elementos")
        esperadas = _clases_con_foto_esperadas()
        self.assertEqual(esperadas, {"II", "III", "IV", "V"})
        for clase in CLASES:
            with self.subTest(clase=clase):
                self.assertEqual(_evaluar_disyuncion(foto["obligatorio"], "clase", clase), clase in esperadas)
        self.assertEqual(F.CLASE_MIN_FOTO, "II")

    def test_fotos_como_image_con_max_pixels(self) -> None:
        fotos = {n: c for n, c in F.campos().items() if c["tipo"] == "image"}
        self.assertEqual(
            set(fotos),
            {
                "foto_fachada",
                "foto_relacion_muro_columna",
                "prevalente_foto",
                "foto",
                "foto_detalle",
                "ne_foto_elemento",
                "ne_foto",
            },
        )
        for nombre, c in fotos.items():
            with self.subTest(foto=nombre):
                self.assertEqual(c["parametros"], "max-pixels=1024")

    def test_cobertura_pedida(self) -> None:
        """Campos que el brief pide en el formulario, con su tipo y su bloque."""
        esperados = {
            "evaluador_id": ("text", "evaluador"),
            "evaluador_nombre": ("text", "evaluador"),
            "rol": ("select_one", "evaluador"),
            "matricula": ("text", "evaluador"),
            "edificacion_id": ("text", "edificacion"),
            "edificacion_nombre": ("text", "edificacion"),
            "municipio": ("select_one", "edificacion"),
            "uso": ("select_one", "edificacion"),
            "sistema": ("select_one", "edificacion"),
            "taxonomia_gem": ("text", "edificacion"),
            "pisos": ("integer", "edificacion"),
            "epoca": ("select_one", "edificacion"),
            "ubicacion": ("geopoint", "edificacion"),
            "foto_relacion_muro_columna": ("image", "edificacion"),
            "evento_id": ("text", "evento"),
            "zona_replicas": ("select_one", "evento"),
            "prevalentes": ("repeat", "condiciones"),
            "prevalente_codigo": ("select_one", "prevalentes"),
            "prevalente_categoria": ("select_one", "prevalentes"),
            "prevalente_descripcion": ("text", "prevalentes"),
            "prevalente_foto": ("image", "prevalentes"),
            "elementos": ("repeat", None),
            "piso": ("integer", "elementos"),
            "direccion": ("select_one", "elementos"),
            "tipo": ("select_one", "elementos"),
            "clase": ("select_one", "elementos"),
            "q": ("decimal", "elementos"),
            "foto": ("image", "elementos"),
            "observaciones_elemento": ("text", "elementos"),
            "ne_elementos": ("repeat", "no_estructural"),
            "ne_nivel_elemento": ("select_one", "ne_elementos"),
            "ne_riesgo_caida_elemento": ("select_one", "ne_elementos"),
            "ne_riesgo_caida": ("select_one", "no_estructural"),
            "ne_area_aislable": ("select_one", "no_estructural"),
            "ne_gas_electrico": ("select_one", "no_estructural"),
            "ne_nivel": ("select_one", "no_estructural"),
            "ne_servicios": ("select_multiple", "no_estructural"),
            "ne_medida_inmediata": ("text", "no_estructural"),
            "ne_foto": ("image", "no_estructural"),
            "observaciones": ("text", None),
        }
        campos = F.campos()
        for nombre, (tipo, grupo) in esperados.items():
            with self.subTest(campo=nombre):
                self.assertIn(nombre, campos)
                self.assertEqual(campos[nombre]["tipo"], tipo)
                self.assertEqual(campos[nombre]["grupo"], grupo)
        self.assertEqual(campos["matricula"]["relevante"], "${rol} = 'ingeniero'")
        self.assertEqual(campos["matricula"]["obligatorio"], "yes")
        self.assertEqual(campos["q"]["obligatorio"], "")
        self.assertEqual(campos["ne_area_aislable"]["relevante"], "${ne_riesgo_caida} = 'si'")
        self.assertEqual(campos["ne_elementos"]["ruta"], "no_estructural/ne_elementos")
        self.assertEqual(campos["prevalente_foto"]["repeticion"], "prevalentes")

    def test_relacion_muro_columna_relevante_en_relleno_y_confinada(self) -> None:
        campo = F.campos()["foto_relacion_muro_columna"]
        relevante = campo["relevante"]
        # Primero la disyunción por sistema; después, el sistema mixto con muros de relleno o de mampostería.
        por_sistema, sep, mixto = relevante.partition(" or (${sistema} = 'mixto' and ")
        self.assertTrue(sep, relevante)
        for sistema in SISTEMAS:
            with self.subTest(sistema=sistema):
                self.assertEqual(
                    _evaluar_disyuncion(por_sistema, "sistema", sistema),
                    sistema in ("portico_cr_relleno", "mamposteria_confinada"),
                )
        self.assertEqual(mixto, "count(${elementos}[tipo = 'muro_relleno' or tipo = 'muro_mamposteria']) > 0)")
        # Cuando es relevante, el formulario la exige (la alerta del motor dice que es obligatoria).
        self.assertEqual(campo["obligatorio"], "yes")

    def test_tipo_de_elemento_filtrado_por_sistema(self) -> None:
        self.assertEqual(F.campos()["tipo"]["filtro"], "selected(sistemas, ${sistema})")
        self.assertEqual(set(F.TIPOS_POR_SISTEMA), set(SISTEMAS))
        for sistema, tipos in F.TIPOS_POR_SISTEMA.items():
            with self.subTest(sistema=sistema):
                self.assertTrue(tipos)
                self.assertTrue(set(tipos) <= set(TIPOS_ELEMENTO))
        self.assertEqual(set(F.TIPOS_POR_SISTEMA["mixto"]), set(TIPOS_ELEMENTO))
        self.assertEqual(
            set(F.TIPOS_POR_SISTEMA["mamposteria_confinada"]), {"muro_mamposteria", "columna_ductil", "columna_fragil"}
        )
        self.assertEqual(set(F.TIPOS_POR_SISTEMA["tierra"]), {"muro_tierra"})
        self.assertIn("muro_relleno", F.TIPOS_POR_SISTEMA["portico_cr_relleno"])
        self.assertNotIn("muro_relleno", F.TIPOS_POR_SISTEMA["portico_cr"])
        self.assertNotIn("muro_tierra", F.TIPOS_POR_SISTEMA["portico_cr"])
        # La columna «sistemas» de choices es la lista inversa de TIPOS_POR_SISTEMA.
        for fila in (f for f in F.CHOICES if f["list_name"] == "tipos_elemento"):
            with self.subTest(tipo=fila["name"]):
                esperados = {s for s, tipos in F.TIPOS_POR_SISTEMA.items() if fila["name"] in tipos}
                self.assertEqual(set(fila["sistemas"].split()), esperados)
                self.assertIn("mixto", esperados)

    @unittest.skipIf(coherencia is None, "precare.coherencia no está disponible")
    def test_filtro_coincide_con_el_control_de_coherencia(self) -> None:
        """El formulario ofrece justo los tipos que el motor acepta para cada sistema."""
        assert coherencia is not None
        self.assertEqual(
            {s: set(t) for s, t in F.TIPOS_POR_SISTEMA.items()},
            {s: set(t) for s, t in coherencia.TIPOS_POR_SISTEMA.items()},
        )
        self.assertEqual(
            set(F.SISTEMAS_CON_RELACION_MURO_COLUMNA), set(coherencia.SISTEMAS_CON_RELACION_MURO_COLUMNA)
        )

    def test_colapso_parcial_fija_D(self) -> None:
        restriccion = F.campos()["prevalente_categoria"]["restriccion"]
        self.assertEqual(restriccion, "${prevalente_codigo} != 'colapso_parcial' or . = 'D'")

    def test_convertir_sin_pyxform_devuelve_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "x.xml"
            with mock.patch.dict(sys.modules, {"pyxform": None, "pyxform.xls2xform": None}):
                self.assertFalse(F.convertir_xform(Path(tmp) / "no_existe.xlsx", destino))
            self.assertFalse(destino.exists())

    def test_construir_sin_openpyxl_lanza_import_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"openpyxl": None, "openpyxl.styles": None}):
                with self.assertRaises(ImportError):
                    F.construir_xlsform(Path(tmp) / "x.xlsx")


@unittest.skipUnless(HAY_OPENPYXL, "openpyxl no está instalado")
class TestXLSForm(unittest.TestCase):
    def _comprobar_libro(self, ruta: Path) -> None:
        from openpyxl import load_workbook

        libro = load_workbook(ruta)
        self.assertEqual(libro.sheetnames, ["survey", "choices", "settings"])
        cabecera, filas = _filas_hoja(libro["survey"])
        self.assertEqual(tuple(cabecera), F.COLUMNAS_SURVEY)
        self.assertEqual(filas, _filas_spec(F.SURVEY))
        cabecera, filas = _filas_hoja(libro["choices"])
        self.assertEqual(tuple(cabecera), F.COLUMNAS_CHOICES)
        self.assertEqual(filas, _filas_spec(F.CHOICES))
        cabecera, filas = _filas_hoja(libro["settings"])
        self.assertEqual(tuple(cabecera), F.COLUMNAS_SETTINGS)
        self.assertEqual(filas, [F.SETTINGS])
        # Los códigos se guardan como texto: se conservan los ceros a la izquierda.
        hoja = libro["choices"]
        celdas = {(c.value, c.data_type) for fila in hoja.iter_rows(min_col=2, max_col=2) for c in fila}
        self.assertIn(("05001", "s"), celdas)
        self.assertIn(("05", "s"), celdas)
        self.assertIn(("0", "s"), celdas)

    def test_construye_las_tres_hojas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ruta = F.construir_xlsform(Path(tmp) / "sub" / "care_v0lab.xlsx")
            self.assertTrue(ruta.is_file())
            self._comprobar_libro(ruta)

    def test_xlsx_publicado_al_dia(self) -> None:
        self.assertTrue(XLSX_PUBLICADO.is_file(), f"Falta {XLSX_PUBLICADO}")
        self._comprobar_libro(XLSX_PUBLICADO)


@unittest.skipUnless(HAY_OPENPYXL and HAY_PYXFORM, "openpyxl o pyxform no están instalados")
class TestConversionPyxform(unittest.TestCase):
    def test_convierte_sin_errores_ni_avisos(self) -> None:
        version = importlib.metadata.version("pyxform")
        if version != PYXFORM_PUBLICADO:
            self.skipTest(
                f"el XForm publicado se generó con pyxform {PYXFORM_PUBLICADO} (requirements-opcionales.txt); con "
                f"pyxform {version} la salida puede diferir byte a byte"
            )
        with tempfile.TemporaryDirectory() as tmp:
            xlsx = F.construir_xlsform(Path(tmp) / "care_v0lab.xlsx")
            xml = Path(tmp) / "care_v0lab.xml"
            avisos: list[str] = []
            self.assertTrue(F.convertir_xform(xlsx, xml, avisos=avisos))
            self.assertEqual(avisos, [])
            raiz = _xform(xml)
            self.assertEqual(raiz.tag, f"{HTML}html")
            self.assertEqual(xml.read_bytes(), XML_PUBLICADO.read_bytes(), "El XForm publicado no está al día")

    def test_generar_escribe_los_dos_archivos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rutas = F.generar(Path(tmp))
            self.assertEqual(rutas["xlsx"], Path(tmp) / "care_v0lab.xlsx")
            self.assertEqual(rutas["xml"], Path(tmp) / "care_v0lab.xml")
            self.assertTrue(all(r is not None and r.is_file() for r in rutas.values()))


class TestXFormPublicado(unittest.TestCase):
    """Revisa el XForm publicado en care/formulario (solo biblioteca estándar)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not XML_PUBLICADO.is_file():
            raise AssertionError(f"Falta {XML_PUBLICADO}: genérelo con python -m precare.formulario")
        cls.raiz = _xform(XML_PUBLICADO)
        cls.binds = _binds(cls.raiz)
        cls.instancias = _instancias(cls.raiz)

    def test_raiz_id_y_version(self) -> None:
        principal = self.instancias[None]
        datos = list(principal)[0]
        self.assertEqual(datos.attrib["id"], "care_v0lab")
        self.assertEqual(datos.attrib["version"], "2026102101")
        titulo = self.raiz.find(f"{HTML}head/{HTML}title")
        self.assertIsNotNone(titulo)
        self.assertEqual(titulo.text, F.TITULO_FORMULARIO)

    def test_cada_campo_tiene_su_bind_y_tipo(self) -> None:
        raiz_datos = list(self.instancias[None])[0].tag.replace(XF, "")
        for nombre, c in F.campos().items():
            ruta = f"/{raiz_datos}/{c['ruta']}"
            with self.subTest(campo=nombre):
                if c["tipo"] in ("group", "repeat"):
                    continue
                self.assertIn(ruta, self.binds)
                self.assertEqual(self.binds[ruta]["type"], TIPO_XFORM[c["tipo"]])
                if c["tipo"] == "image":
                    self.assertEqual(self.binds[ruta][f"{ORX}max-pixels"], "1024")

    def test_repeticiones_en_el_cuerpo(self) -> None:
        repeticiones = {r.attrib["nodeset"] for r in self.raiz.iter(f"{XF}repeat")}
        self.assertEqual(
            repeticiones,
            {"/data/condiciones/prevalentes", "/data/elementos", "/data/no_estructural/ne_elementos"},
        )

    def test_foto_requerida_desde_clase_II_en_el_xform(self) -> None:
        requerido = self.binds["/data/elementos/foto"]["required"]
        clases = set(re.findall(r"\.\./clase\s*=\s*'([^']+)'", requerido))
        self.assertEqual(clases, _clases_con_foto_esperadas())
        self.assertNotIn("true()", requerido)

    def test_listas_del_xform_coinciden_con_el_modelo(self) -> None:
        def nombres(lista: str) -> list[str]:
            raiz = self.instancias[lista].find(f"{XF}root")
            return [i.findtext(f"{XF}name") for i in raiz.findall(f"{XF}item")]  # type: ignore[union-attr]

        self.assertEqual(nombres("usos"), list(USOS))
        self.assertEqual(nombres("sistemas"), list(SISTEMAS))
        self.assertEqual(nombres("epocas"), list(EPOCAS))
        self.assertEqual(nombres("tipos_elemento"), list(TIPOS_ELEMENTO))
        self.assertEqual(nombres("condiciones_prevalentes"), list(CONDICIONES_PREVALENTES))
        self.assertEqual(nombres("clases"), list(CLASES))
        self.assertEqual(nombres("niveles_no_estructural"), list(NIVELES_NO_ESTRUCTURAL))
        self.assertEqual(nombres("direcciones"), list(DIRECCIONES))
        self.assertEqual(set(nombres("municipios")), set(MUNICIPIOS_BRIEF))

    def test_municipios_llevan_departamento_y_zona(self) -> None:
        raiz = self.instancias["municipios"].find(f"{XF}root")
        assert raiz is not None
        for item in raiz.findall(f"{XF}item"):
            codigo = item.findtext(f"{XF}name") or ""
            with self.subTest(divipola=codigo):
                self.assertEqual(item.findtext(f"{XF}departamento"), codigo[:2])
                self.assertEqual(item.findtext(f"{XF}zona") or "", F.MUNICIPIOS[codigo].zona)

    def test_zona_se_llena_al_elegir_el_municipio(self) -> None:
        valores = [
            s.attrib["value"]
            for s in self.raiz.iter(f"{XF}setvalue")
            if s.attrib.get("ref") == "/data/evento/zona_replicas" and s.attrib.get("event") == "xforms-value-changed"
        ]
        self.assertEqual(len(valores), 1)
        self.assertIn("instance('municipios')", valores[0])
        self.assertIn("/data/edificacion/municipio", valores[0])



class TestRestriccionesCorregidas(unittest.TestCase):
    """Restricciones del formulario agregadas tras la revisión del prototipo."""

    def test_q_no_aplica_al_nudo(self) -> None:
        self.assertEqual(F.campos()["q"]["relevante"], "${tipo} != 'nudo'")

    def test_medida_inmediata_con_un_elemento_severo(self) -> None:
        relevante = F.campos()["ne_medida_inmediata"]["relevante"]
        self.assertIn("count(${ne_elementos}[ne_nivel_elemento = 'severo']) > 0", relevante)

    def test_nivel_global_no_menor_que_el_de_los_elementos(self) -> None:
        fila = next(f for f in F.SURVEY if f.get("name") == "ne_nivel")
        restriccion = fila["constraint"]
        # Con un elemento severo solo vale «severo»; con uno moderado, «moderado» o «severo»; con uno leve, cualquiera menos «ninguno».
        for nivel, prohibe in (("severo", "ninguno leve moderado"), ("moderado", "ninguno leve"), ("leve", "ninguno")):
            with self.subTest(nivel_elemento=nivel):
                termino = next(t for t in restriccion.split(" and not") if f"ne_nivel_elemento = '{nivel}'" in t)
                self.assertEqual(set(re.findall(r"\. = '([a-z]+)'", termino)), set(prohibe.split()))
        self.assertIn("menor que el del elemento", fila["constraint_message"])

    @unittest.skipUnless(XML_PUBLICADO.is_file(), "falta el XForm publicado")
    def test_en_el_xform_publicado(self) -> None:
        binds = _binds(_xform(XML_PUBLICADO))
        self.assertEqual(binds["/data/edificacion/foto_relacion_muro_columna"]["required"], "true()")
        self.assertIn("!= 'nudo'", binds["/data/elementos/q"]["relevant"])
        self.assertIn("ne_nivel_elemento = 'severo'", binds["/data/no_estructural/ne_nivel"]["constraint"])


if __name__ == "__main__":
    unittest.main()
