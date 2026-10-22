# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas del tablero territorial (HTML autocontenido con mapa SVG).

Los registros de edificación se arman a mano; los conteos, el orden de la cola
y el de la tabla esperados se deducen aquí de esos registros, no de la salida.
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import types
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

import precare
from precare import tablero as tb
from precare.documentos import COLOR_CATEGORIA

AHORA = "2026-10-21T12:00:00-05:00"
QUIBDO = (5.682166, -76.638144)
ISTMINA = (5.153946, -76.68518)
TUMACO = (1.807399, -78.764073)
MEDELLIN = (6.246631, -75.581775)
NOMBRE_PELIGROSO = "<script>alert('x')</script> & Cía"


def registro(eid, nombre, municipio, divipola, departamento, punto, categoria, r, prioridad, estado,
             calculado="2026-10-21T08:00:00-05:00", uso="vivienda"):
    lat, lon = punto if punto else (None, None)
    return {
        "edificacion_id": eid,
        "nombre": nombre,
        "municipio": municipio,
        "divipola": divipola,
        "departamento": departamento,
        "uso": uso,
        "categoria": categoria,
        "r_min": r,
        "prioridad": prioridad,
        "estado": estado,
        "inspeccion_id": f"INS-{eid}",
        "fecha": "2026-10-21",
        "calculado_en": calculado,
        "n_alertas": 0,
        "lat": lat,
        "lon": lon,
    }


def registros() -> list[dict]:
    return [
        registro("EDI-1", "Casa A", "Quibdó", "27001", "Chocó", QUIBDO, "A", 0.97, "baja", "emitida"),
        registro("EDI-2", "Bloque C", "Quibdó", "27001", "Chocó", QUIBDO, "C", 0.55, "media", "en_revision"),
        registro("EDI-3", NOMBRE_PELIGROSO, "Istmina", "27361", "Chocó", ISTMINA, "B", 0.85, "baja", "emitida"),
        registro("EDI-4", "Escuela D", "San Andrés de Tumaco", "52835", "Nariño", TUMACO, "D", 0.0, "alta", "en_revision",
                 calculado="2026-10-20T09:00:00-05:00", uso="educativa"),
        registro("EDI-5", "Oficina C", "Medellín", "05001", "Antioquia", MEDELLIN, "C", 0.58, "media", "emitida"),
    ]


# Lo esperado, deducido a mano de los registros:
POR_CATEGORIA = {"A": 1, "B": 1, "C": 2, "D": 1}
# Cola: EDI-4 (alta, D) antes que EDI-2 (media, C). EDI-4 venció el 2026-10-21 09:00
# (calculada el 20 a las 09:00 + 24 h; a las 12:00 ya está vencida) y EDI-2 vence el 2026-10-22 08:00.
ORDEN_COLA = ["EDI-4", "EDI-2"]
# Tabla: alta (EDI-4); media con C y R creciente (EDI-2 0,55; EDI-5 0,58); baja con B antes que A (EDI-3, EDI-1).
ORDEN_TABLA = ["EDI-4", "EDI-2", "EDI-5", "EDI-3", "EDI-1"]


class Recolector(HTMLParser):
    """Guarda las etiquetas de apertura en orden, con sus atributos."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.etiquetas: list[tuple[str, dict[str, str]]] = []

    def handle_starttag(self, tag, attrs):
        self.etiquetas.append((tag, {k: v or "" for k, v in attrs}))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)


def recolectar(html_texto: str) -> list[tuple[str, dict[str, str]]]:
    r = Recolector()
    r.feed(html_texto)
    return r.etiquetas


def puntos_del_mapa(html_texto: str) -> list[dict]:
    """Cada ``g.punto`` con el relleno y el centro de su marca."""
    puntos: list[dict] = []
    for tag, attrs in recolectar(html_texto):
        clases = attrs.get("class", "").split()
        if tag == "g" and "punto" in clases:
            puntos.append(dict(attrs))
        elif tag == "circle" and "marca" in clases and puntos:
            puntos[-1].update(fill=attrs["fill"], cx=float(attrs["cx"]), cy=float(attrs["cy"]))
    return puntos


def tabla(html_texto: str, id_tabla: str) -> str:
    inicio = html_texto.index(f'id="{id_tabla}"')
    return html_texto[inicio : html_texto.index("</table>", inicio)]


def filas(fragmento: str) -> dict[str, str]:
    return {m.group(1): m.group(0) for m in re.finditer(r'<tr data-edificacion="([^"]+)".*?</tr>', fragmento, re.S)}


class PruebaResumen(unittest.TestCase):
    def test_conteos(self):
        r = tb.resumir(registros())
        self.assertEqual(r["total"], 5)
        self.assertEqual(r["por_categoria"], POR_CATEGORIA)
        self.assertEqual(r["en_revision"], 2)
        self.assertEqual(r["prioridad_alta"], 1)
        municipios = {m["municipio"]: m for m in r["por_municipio"]}
        self.assertEqual(set(municipios), {"Quibdó", "Istmina", "San Andrés de Tumaco", "Medellín"})
        self.assertEqual((municipios["Quibdó"]["A"], municipios["Quibdó"]["C"], municipios["Quibdó"]["total"]), (1, 1, 2))
        self.assertEqual(municipios["San Andrés de Tumaco"]["D"], 1)

    def test_ordenes(self):
        self.assertEqual([e["edificacion_id"] for e in tb.ordenar_edificaciones(registros())], ORDEN_TABLA)
        self.assertEqual([f["edificacion_id"] for f in tb.cola_desde_edificaciones(registros())], ORDEN_COLA)

    def test_la_cola_ordena_por_prioridad_categoria_y_vencimiento(self):
        filas = [
            {"edificacion_id": "X", "prioridad": "media", "categoria": "C", "vence": "2026-10-21T09:00:00-05:00"},
            {"edificacion_id": "Y", "prioridad": "alta", "categoria": "D", "vence": "2026-10-22T09:00:00-05:00"},
            {"edificacion_id": "Z", "prioridad": "alta", "categoria": "C", "vence": "2026-10-21T08:00:00-05:00"},
            {"edificacion_id": "W", "prioridad": "alta", "categoria": "C", "vence": "2026-10-21T07:00:00-05:00"},
        ]
        # Alta antes que media; dentro de alta, D antes que C; entre las C, la que vence antes.
        self.assertEqual([f["edificacion_id"] for f in tb.ordenar_cola(filas)], ["Y", "W", "Z", "X"])


class PruebaHtml(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datos = registros()
        cls.cola = tb.cola_desde_edificaciones(cls.datos)
        cls.html = tb.html_tablero(cls.datos, cls.cola, ahora=AHORA)

    def test_documento_basico(self):
        self.assertTrue(self.html.startswith("<!doctype html>"))
        self.assertIn('<html lang="es">', self.html)
        self.assertIn('<meta charset="utf-8">', self.html)
        self.assertIn('name="viewport"', self.html)
        self.assertIn(precare.AVISO_LABORATORIO, self.html)
        for seccion in ("aviso-laboratorio", "resumen", "mapa", "cola", "edificaciones"):
            with self.subTest(seccion=seccion):
                self.assertIn(f'id="{seccion}"', self.html)

    def test_autocontenido(self):
        self.assertIsNone(re.search(r"https?:|ftp:|//[a-z0-9.-]+\.[a-z]{2,}", self.html, re.I))
        for prohibido in ("<link", "<img", "<iframe", "@import", "url(", "<object", "<embed"):
            with self.subTest(prohibido=prohibido):
                self.assertNotIn(prohibido, self.html.lower())
        for tag, attrs in recolectar(self.html):
            for atributo in ("src", "href", "xlink:href", "action"):
                if atributo in attrs:
                    with self.subTest(tag=tag, atributo=atributo):
                        self.assertTrue(attrs[atributo].startswith(("#", "data:")))

    def test_resumen_por_categoria_y_municipio(self):
        conteos = {
            attrs["data-categoria"]: int(attrs["data-conteo"])
            for tag, attrs in recolectar(self.html)
            if tag == "li" and "categoria" in attrs.get("class", "").split()
        }
        self.assertEqual(conteos, POR_CATEGORIA)
        self.assertIn('id="kpi-total">5<', self.html)
        self.assertIn('id="kpi-cola">2<', self.html)
        self.assertIn('id="kpi-alta">1<', self.html)
        fila = re.search(r'<tr data-municipio="Quibdó">(.*?)</tr>', tabla(self.html, "tabla-municipios"), re.S).group(1)
        celdas = dict(re.findall(r'data-categoria="([A-D])">(\d+)<', fila))
        self.assertEqual(celdas, {"A": "1", "B": "0", "C": "1", "D": "0"})
        self.assertIn('<td class="num total">2</td>', fila)

    def test_cola_de_revision(self):
        fragmento = tabla(self.html, "tabla-cola")
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', fragmento), ORDEN_COLA)
        por_id = filas(fragmento)
        self.assertIn("Vencida", por_id["EDI-4"])
        self.assertIn("2026-10-21 09:00 (UTC-05:00)", por_id["EDI-4"])
        self.assertIn("Pendiente", por_id["EDI-2"])
        self.assertIn("2026-10-22 08:00 (UTC-05:00)", por_id["EDI-2"])

    def test_tabla_de_edificaciones(self):
        fragmento = tabla(self.html, "tabla-edificaciones")
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', fragmento), ORDEN_TABLA)
        por_id = filas(fragmento)
        esperado = {
            "EDI-4": ("D: No ocupar", "0,000", "alta", "En revisión"),
            "EDI-2": ("C: Evacuación temporal y apuntalamiento", "0,550", "media", "En revisión"),
            "EDI-5": ("C: Evacuación temporal y apuntalamiento", "0,580", "media", "Emitida"),
            "EDI-3": ("B: Ocupación restringida", "0,850", "baja", "Emitida"),
            "EDI-1": ("A: Ocupación normal", "0,970", "baja", "Emitida"),
        }
        for eid, (categoria, r, prioridad, estado) in esperado.items():
            with self.subTest(edificacion=eid):
                fila = por_id[eid]
                self.assertIn(categoria, fila)
                self.assertIn(f'<td class="num r">{r}</td>', fila)
                self.assertIn(f'<td class="prioridad">{prioridad}</td>', fila)
                self.assertIn(f'<td class="estado">{estado}</td>', fila)

    def test_mapa_un_punto_por_edificacion_coloreado_por_categoria(self):
        puntos = puntos_del_mapa(self.html)
        self.assertEqual(sorted(p["data-id"] for p in puntos), [f"EDI-{i}" for i in range(1, 6)])
        categoria_de = {e["edificacion_id"]: e["categoria"] for e in self.datos}
        for p in puntos:
            with self.subTest(edificacion=p["data-id"]):
                self.assertEqual(p["data-categoria"], categoria_de[p["data-id"]])
                self.assertEqual(p["fill"], COLOR_CATEGORIA[categoria_de[p["data-id"]]])
        self.assertEqual(len(set(COLOR_CATEGORIA.values())), 4)

    def test_puntos_dentro_del_mapa_y_superpuestos_separados(self):
        puntos = {p["data-id"]: p for p in puntos_del_mapa(self.html)}
        for p in puntos.values():
            with self.subTest(edificacion=p["data-id"]):
                self.assertTrue(tb.MARGEN_IZQ <= p["cx"] <= tb.ANCHO_MAPA - tb.MARGEN_DER)
                self.assertTrue(tb.MARGEN_SUP <= p["cy"] <= tb.ALTO_MAPA - tb.MARGEN_INF)
        # EDI-1 y EDI-2 están en el mismo punto: se dibujan separados, con guía hasta la ubicación real.
        d = math.dist((puntos["EDI-1"]["cx"], puntos["EDI-1"]["cy"]), (puntos["EDI-2"]["cx"], puntos["EDI-2"]["cy"]))
        self.assertGreaterEqual(d, 2 * tb.RADIO_PUNTO)
        self.assertEqual(self.html.count('class="guia"'), 2)
        # La geografía se conserva: Medellín al norte y al este de Tumaco.
        self.assertLess(puntos["EDI-5"]["cy"], puntos["EDI-4"]["cy"])
        self.assertGreater(puntos["EDI-5"]["cx"], puntos["EDI-4"]["cx"])

    def test_texto_del_usuario_escapado(self):
        self.assertNotIn("<script>alert", self.html)
        self.assertIn("&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt; &amp; Cía", self.html)
        self.assertEqual(self.html.count("<script>"), 1)  # solo el guion propio del tablero

    def test_sin_coordenadas_no_hay_punto_pero_si_fila(self):
        datos = registros() + [registro("EDI-6", "Sin punto", "Quibdó", "27001", "Chocó", None, "B", 0.9, "baja", "emitida")]
        html = tb.html_tablero(datos, [], ahora=AHORA)
        self.assertEqual(len(puntos_del_mapa(html)), 5)
        self.assertIn('data-edificacion="EDI-6"', tabla(html, "tabla-edificaciones"))
        self.assertIn("No hay fichas pendientes", html)

    def test_sin_edificaciones(self):
        html = tb.html_tablero([], [], ahora=AHORA)
        self.assertIn("No hay edificaciones con coordenadas", html)
        self.assertIn("No hay edificaciones registradas", html)
        self.assertIn('id="kpi-total">0<', html)


class PruebaProyeccion(unittest.TestCase):
    def setUp(self):
        self.coords = [QUIBDO, TUMACO, MEDELLIN]
        self.marco = tb.marco_mapa(self.coords)

    def test_equirectangular(self):
        lat_min, lat_max = TUMACO[0], MEDELLIN[0]
        lon_min, lon_max = TUMACO[1], MEDELLIN[1]
        k = math.cos(math.radians((lat_min + lat_max) / 2))
        self.assertAlmostEqual(self.marco["k"], k, places=12)
        x_ne, y_ne = tb.proyectar(lat_max, lon_max, self.marco)
        x_so, y_so = tb.proyectar(lat_min, lon_min, self.marco)
        # Misma escala en los dos ejes: Δx/Δy = (Δλ·cos φ0)/Δφ.
        self.assertAlmostEqual((x_ne - x_so) / (y_so - y_ne), (lon_max - lon_min) * k / (lat_max - lat_min), places=9)
        # La esquina noroeste del recuadro de datos es el origen (x0, y0).
        self.assertEqual(tb.proyectar(lat_max, lon_min, self.marco), (self.marco["x0"], self.marco["y0"]))

    def test_ajuste_al_area_util(self):
        m = self.marco
        ancho_util = tb.ANCHO_MAPA - tb.MARGEN_IZQ - tb.MARGEN_DER - 2 * tb.RELLENO_PX
        alto_util = tb.ALTO_MAPA - tb.MARGEN_SUP - tb.MARGEN_INF - 2 * tb.RELLENO_PX
        ancho_datos = (m["lon_max"] - m["lon_min"]) * m["k"] * m["s"]
        alto_datos = (m["lat_max"] - m["lat_min"]) * m["s"]
        self.assertLessEqual(ancho_datos, ancho_util + 1e-9)
        self.assertLessEqual(alto_datos, alto_util + 1e-9)
        self.assertTrue(math.isclose(ancho_datos, ancho_util) or math.isclose(alto_datos, alto_util))

    def test_ida_y_vuelta(self):
        for lat, lon in self.coords:
            with self.subTest(lat=lat, lon=lon):
                lat2, lon2 = tb.desproyectar(*tb.proyectar(lat, lon, self.marco), self.marco)
                self.assertAlmostEqual(lat2, lat, places=9)
                self.assertAlmostEqual(lon2, lon, places=9)

    def test_un_solo_punto(self):
        m = tb.marco_mapa([QUIBDO])
        x, y = tb.proyectar(*QUIBDO, m)
        self.assertAlmostEqual(x, (tb.MARGEN_IZQ + tb.ANCHO_MAPA - tb.MARGEN_DER) / 2, places=6)
        self.assertAlmostEqual(y, (tb.MARGEN_SUP + tb.ALTO_MAPA - tb.MARGEN_INF) / 2, places=6)

    def test_rotulos_no_tapan_puntos(self):
        # Dos municipios vecinos (como Tumaco y Barbacoas): el rótulo largo de debajo taparía al otro punto.
        posiciones = [(300.0, 400.0), (360.0, 404.0)]
        grupos = {"San Andrés de Tumaco": [0], "Barbacoas": [1]}
        area = (tb.MARGEN_IZQ, tb.MARGEN_SUP, tb.ANCHO_MAPA - tb.MARGEN_DER, tb.ALTO_MAPA - tb.MARGEN_INF)
        rotulos = tb.colocar_rotulos(grupos, posiciones, area)
        self.assertEqual({r[0] for r in rotulos}, set(grupos))
        margen = tb.RADIO_PUNTO + 2
        cajas_puntos = [(x - margen, y - margen, x + margen, y + margen) for x, y in posiciones]
        cajas = [tb._caja_rotulo(texto, x, y, ancla) for texto, x, y, ancla in rotulos]
        for caja in cajas:
            for punto in cajas_puntos:
                self.assertFalse(tb._se_cruzan(caja, punto))
        self.assertFalse(tb._se_cruzan(cajas[0], cajas[1]))

    def test_separar_superpuestos(self):
        posiciones = [(100.0, 100.0), (100.0, 100.0), (100.0, 100.0), (400.0, 300.0)]
        salida = tb.separar_superpuestos(posiciones, radio=9.0)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertGreaterEqual(math.dist(salida[i], salida[j]), 18.0)
        cx = sum(p[0] for p in salida[:3]) / 3
        cy = sum(p[1] for p in salida[:3]) / 3
        self.assertAlmostEqual(cx, 100.0, places=9)
        self.assertAlmostEqual(cy, 100.0, places=9)
        self.assertEqual(salida[3], (400.0, 300.0))


class PruebaNormalizacion(unittest.TestCase):
    def test_entidad_geojson_con_propiedades_anidadas(self):
        e = tb.normalizar_edificacion(
            {"nombre": "Bloque", "municipio": "Quibdó", "municipio_divipola": "27001",
             "ficha": {"categoria": "c", "r_min": "0.7", "prioridad": "Media", "estado": "en_revision", "calculado_en": "2026-10-21T08:00:00-05:00"}},
            {"type": "Point", "coordinates": [-76.6, 5.6]},
            "EDI-9",
        )
        self.assertEqual(e["edificacion_id"], "EDI-9")
        self.assertEqual((e["categoria"], e["r_min"], e["prioridad"], e["estado"]), ("C", 0.7, "media", "en_revision"))
        self.assertEqual((e["lat"], e["lon"]), (5.6, -76.6))
        self.assertEqual(e["divipola"], "27001")

    def test_categoria_desconocida_y_r_invalido(self):
        e = tb.normalizar_edificacion({"edificacion_id": "X", "categoria": "Z", "r_min": "nan"})
        self.assertIsNone(e["categoria"])
        self.assertIsNone(e["r_min"])
        self.assertIsNone(e["lat"])

    def test_cola_completa_datos_desde_la_edificacion(self):
        edificaciones = registros()
        cola = tb.normalizar_cola([{"id": 7, "edificacion_id": "EDI-2", "calculado_en": "2026-10-21T08:00:00-05:00", "alertas": ["a", "b"]}], edificaciones)
        self.assertEqual(len(cola), 1)
        f = cola[0]
        self.assertEqual((f["ficha_id"], f["nombre"], f["municipio"], f["categoria"], f["n_alertas"]), ("7", "Bloque C", "Quibdó", "C", 2))
        self.assertEqual(f["vence"], "2026-10-22T08:00-05:00")


class PruebaGenerarTablero(unittest.TestCase):
    """``generar_tablero`` con una plataforma simulada que cumple la interfaz del brief."""

    def plataforma_simulada(self) -> types.ModuleType:
        datos = registros()

        def exportar_geojson(conn, ruta):
            entidades = []
            for e in datos:
                entidades.append(
                    {
                        "type": "Feature",
                        "id": e["edificacion_id"],
                        "geometry": {"type": "Point", "coordinates": [e["lon"], e["lat"]]},
                        "properties": {
                            "edificacion_id": e["edificacion_id"],
                            "nombre": e["nombre"],
                            "municipio": e["municipio"],
                            "municipio_divipola": e["divipola"],
                            "departamento": e["departamento"],
                            "uso": e["uso"],
                            "ficha": {"categoria": e["categoria"], "r_min": e["r_min"], "prioridad": e["prioridad"],
                                      "estado": e["estado"], "calculado_en": e["calculado_en"]},
                        },
                    }
                )
            Path(ruta).write_text(json.dumps({"type": "FeatureCollection", "features": entidades}), encoding="utf-8")
            return Path(ruta)

        def cola_revision(conn):
            return [
                {"ficha_id": 2, "edificacion_id": "EDI-2", "categoria": "C", "calculado_en": "2026-10-21T08:00:00-05:00"},
                {"ficha_id": 4, "edificacion_id": "EDI-4", "categoria": "D", "calculado_en": "2026-10-20T09:00:00-05:00"},
            ]

        modulo = types.ModuleType("precare.plataforma")
        modulo.exportar_geojson = exportar_geojson
        modulo.cola_revision = cola_revision
        return modulo

    def test_generar_tablero(self):
        simulada = self.plataforma_simulada()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"precare.plataforma": simulada}), \
                mock.patch.object(precare, "plataforma", simulada, create=True):
            ruta = tb.generar_tablero(object(), Path(tmp) / "sub" / "tablero.html", ahora=AHORA)
            self.assertTrue(ruta.is_file())
            html = ruta.read_text(encoding="utf-8")
        self.assertEqual(len(puntos_del_mapa(html)), 5)
        fragmento = tabla(html, "tabla-cola")
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', fragmento), ORDEN_COLA)
        self.assertIn("Escuela D", filas(fragmento)["EDI-4"])
        self.assertIn("Vencida", filas(fragmento)["EDI-4"])
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', tabla(html, "tabla-edificaciones")), ORDEN_TABLA)
        self.assertIsNone(re.search(r"https?:", html))


try:
    from precare import plataforma as _plataforma
except ImportError:  # el módulo de la plataforma es de otro componente
    _plataforma = None


@unittest.skipIf(_plataforma is None, "requiere precare.plataforma")
class PruebaConLaPlataforma(unittest.TestCase):
    """Integración: fichas registradas en la plataforma SQLite real y tablero generado de ella."""

    def test_tablero_desde_la_plataforma(self):
        from precare.modelo import Resultado, ResultadoPiso
        from precare.tablas import cargar_tablas
        from tests import util

        tablas = cargar_tablas()
        casos = [
            # id, municipio, DIVIPOLA, departamento, zona, punto, categoría, R, banda, prioridad, requiere revisión
            ("EDI-Q1", "Quibdó", "27001", "Chocó", "pacifico_centro", QUIBDO, "A", 0.97, "leve", "baja", False),
            ("EDI-Q2", "Quibdó", "27001", "Chocó", "pacifico_centro", QUIBDO, "C", 0.55, "severo", "media", True),
            ("EDI-T1", "San Andrés de Tumaco", "52835", "Nariño", "narino_costa", TUMACO, "D", 0.0, "colapso", "alta", True),
        ]
        conn = _plataforma.abrir(":memory:")
        try:
            _plataforma.registrar_evento(conn, "SGC-20260810", "2026-08-10", 7.4)
            for eid, municipio, divipola, depto, zona, (lat, lon), cat, r, banda, prioridad, revision in casos:
                edif = util.edificacion(id=eid, nombre=f"Edificación {eid}", municipio=municipio,
                                        municipio_divipola=divipola, departamento=depto, lat=lat, lon=lon)
                insp = util.inspeccion(id=f"INS-{eid}", edificacion=edif, zona_replicas=zona)
                res = Resultado(
                    inspeccion_id=insp.id, edificacion_id=eid, r_min=r, piso_critico=1, direccion_critica="X",
                    r_por_piso=[ResultadoPiso(1, "X", r, 4, 4.0)], banda=banda, nivel_replicas="medio",
                    categoria_r=cat, categoria_prevalentes=None, categoria_no_estructural=None, categoria=cat,
                    causa="R", prioridad=prioridad, medida_inmediata="", alertas=[],
                    requiere_segundo_nivel=revision, aviso_provisional=revision and cat in "BCD",
                    estado="en_revision" if revision else "emitida", version_protocolo=precare.VERSION_PROTOCOLO,
                    version_tablas=tablas.version, calculado_en="2026-10-21T08:00:00-05:00",
                    huella_entrada=insp.huella(), explicacion=[],
                )
                _plataforma.registrar_evaluacion(conn, insp, res, tablas=tablas)
            with tempfile.TemporaryDirectory() as tmp:
                html = tb.generar_tablero(conn, Path(tmp) / "tablero.html", ahora=AHORA).read_text(encoding="utf-8")
        finally:
            conn.close()
        puntos = {p["data-id"]: p for p in puntos_del_mapa(html)}
        self.assertEqual(set(puntos), {"EDI-Q1", "EDI-Q2", "EDI-T1"})
        for eid, *_, cat, _r, _b, _p, _rev in casos:
            with self.subTest(edificacion=eid):
                self.assertEqual(puntos[eid]["fill"], COLOR_CATEGORIA[cat])
        cola = tabla(html, "tabla-cola")
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', cola), ["EDI-T1", "EDI-Q2"])
        self.assertIn("Edificación EDI-T1", filas(cola)["EDI-T1"])
        self.assertIn("2026-10-22 08:00 (UTC-05:00)", filas(cola)["EDI-Q2"])
        self.assertEqual(re.findall(r'<tr data-edificacion="([^"]+)"', tabla(html, "tabla-edificaciones")), ["EDI-T1", "EDI-Q2", "EDI-Q1"])
        self.assertIn('id="kpi-total">3<', html)
        self.assertIsNone(re.search(r"https?:", html))



class PruebaRelojDelTablero(unittest.TestCase):
    """El tablero distingue el instante de corte (reloj fijado, simulado en la campaña) de la hora real de generación."""

    def test_corte_y_hora_real(self):
        html = tb.html_tablero([], [], ahora="2026-10-21T18:00:00-05:00")
        self.assertIn("estado al corte del 2026-10-21 18:00 (UTC-05:00)", html)
        self.assertIn("reloj simulado", html)
        self.assertIn("(hora real)", html)
        self.assertNotIn("generado el 2026-10-21 18:00", html)

    def test_sin_corte_solo_la_hora_real(self):
        html = tb.html_tablero([], [])
        self.assertIn("generado el ", html)
        self.assertNotIn("estado al corte", html)


if __name__ == "__main__":
    unittest.main()
