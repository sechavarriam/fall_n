# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de la lectura de envíos en formato OData de ODK Central (``precare.captura``)."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from precare import captura
from precare import formulario as F
from precare.captura import ErrorEnvio, leer_envio, leer_envios, validar_envio
from precare.modelo import (
    CondicionPrevalente,
    Edificacion,
    Elemento,
    ElementoNoEstructural,
    Evaluador,
    Inspeccion,
    NoEstructural,
)
from tests.util import RAIZ_CARE

EJEMPLOS = RAIZ_CARE / "casos" / "ejemplos"
PORTICO = EJEMPLOS / "envio_portico_cr.json"
MAMPOSTERIA = EJEMPLOS / "envio_mamposteria_confinada.json"
XML_PUBLICADO = RAIZ_CARE / "formulario" / "care_v0lab.xml"

OBSERVACION_EJEMPLO = (
    "Envío de ejemplo del formato (prototipo de laboratorio pre-CaRe v0-lab): "
    "no corresponde a una edificación real."
)


def cargar(ruta: Path) -> dict[str, Any]:
    return json.loads(ruta.read_text(encoding="utf-8"))


def envio_de(ruta: Path) -> dict[str, Any]:
    return cargar(ruta)["value"][0]


def el(
    ident: str,
    piso: int,
    direccion: str,
    tipo: str,
    clase: str,
    q: float | None = None,
    fotos: tuple[str, ...] = (),
    obs: str = "",
) -> Elemento:
    return Elemento(
        id=ident, piso=piso, direccion=direccion, tipo=tipo, clase=clase, q=q, fotos=list(fotos), observaciones=obs
    )


# Inspecciones esperadas, escritas a mano a partir de los dos envíos de ejemplo:
# coordenadas GeoJSON [lon, lat] → (lat, lon); nombre del municipio y del
# departamento por DIVIPOLA; identificador P<piso>-<dirección>-<etiqueta o número
# de orden>; «si»/«no» → booleanos; ne_servicios → perdida_servicios.
ESPERADO_PORTICO = Inspeccion(
    id="uuid:3f6b2c1e-8a4d-4c7e-9b1f-2d5e6a7c8b90",
    edificacion=Edificacion(
        id="EDI-LAB-27001-0001",
        nombre="Sede educativa de ejemplo (caso ficticio de laboratorio)",
        municipio_divipola="27001",
        municipio="Quibdó",
        departamento="Chocó",
        uso="educativa",
        sistema="portico_cr",
        taxonomia_gem="CR+CIP/LFM/HEX:3",
        pisos=3,
        epoca="ccsr84",
        lat=5.68351,
        lon=-76.63902,
    ),
    evaluador=Evaluador(
        id="EV-LAB-01",
        nombre="Evaluadora de laboratorio 01 (ficticia)",
        rol="ingeniero",
        matricula="05202-000000",
        entidad="Laboratorio pre-CaRe",
    ),
    evento_id="SGC-20260810",
    fecha="2026-10-21",
    zona_replicas="pacifico_centro",
    elementos=[
        el("P1-X-C-A1", 1, "X", "columna_ductil", "II", fotos=("1792590206540.jpg",),
           obs="Grietas de flexión en la base, de unos 0,5 mm."),
        el("P1-X-C-A2", 1, "X", "columna_ductil", "III", fotos=("1792590303751.jpg", "1792590400962.jpg"),
           obs="Desprendimiento del recubrimiento en la cabeza."),
        el("P1-X-C-B1", 1, "X", "columna_ductil", "I"),
        el("P1-X-C-B2", 1, "X", "columna_fragil", "II", q=1.5, fotos=("1792590498173.jpg",),
           obs="Columna corta junto a la ventana alta; sección mayor que las demás (Q estimado 1,5)."),
        el("P1-X-N-A2", 1, "X", "nudo", "II", fotos=("1792590595384.jpg",), obs="Fisuras diagonales en el nudo."),
        el("P1-Y-C-A1", 1, "Y", "columna_ductil", "I"),
        el("P1-Y-C-A2", 1, "Y", "columna_ductil", "II", fotos=("1792590692595.jpg",)),
        el("P1-Y-C-B1", 1, "Y", "columna_ductil", "0"),
        el("P1-Y-C-B2", 1, "Y", "columna_fragil", "III", fotos=("1792590789806.jpg", "1792590887017.jpg"),
           obs="Grieta diagonal de cortante."),
        el("P2-X-10", 2, "X", "columna_ductil", "I"),
        el("P2-Y-11", 2, "Y", "columna_ductil", "0"),
    ],
    prevalentes=[],
    no_estructural=NoEstructural(
        elementos=[
            ElementoNoEstructural(tipo="antepecho_parapeto", nivel="moderado", riesgo_caida=True,
                                  fotos=["1792590984228.jpg"]),
            ElementoNoEstructural(tipo="cielo_raso", nivel="leve", riesgo_caida=False, fotos=[]),
        ],
        riesgo_caida=True,
        area_aislable=True,
        gas_o_electrico=False,
        nivel="moderado",
        perdida_servicios=True,
        medida_inmediata=(
            "Retirar el antepecho suelto del tercer piso y acordonar el andén de la fachada norte hasta retirarlo."
        ),
        fotos=["1792591081439.jpg"],
    ),
    fotos_generales={"fachada": ["1792590109329.jpg"]},
    version_formulario="2026102101",
    observaciones=OBSERVACION_EJEMPLO,
    origen="odk",
)

ESPERADO_MAMPOSTERIA = Inspeccion(
    id="uuid:9c2e7a4b-1d3f-4e8a-b6c5-0f1e2d3c4b5a",
    edificacion=Edificacion(
        id="EDI-LAB-52835-0001",
        nombre="Vivienda de ejemplo (caso ficticio de laboratorio)",
        municipio_divipola="52835",
        municipio="San Andrés de Tumaco",
        departamento="Nariño",
        uso="vivienda",
        sistema="mamposteria_confinada",
        taxonomia_gem="MCF+CLBRH/LWAL/HEX:2",
        pisos=2,
        epoca="nsr98",
        lat=1.80655,
        lon=-78.76212,
    ),
    evaluador=Evaluador(
        id="EV-LAB-02",
        nombre="Evaluador de laboratorio 02 (ficticio)",
        rol="ingeniero",
        matricula="52202-000000",
        entidad="Laboratorio pre-CaRe",
    ),
    evento_id="SGC-20260810",
    fecha="2026-10-20",
    zona_replicas="narino_costa",
    elementos=[
        el("P1-X-M-1", 1, "X", "muro_mamposteria", "III", fotos=("1792523340384.jpg", "1792523437595.jpg"),
           obs="Grieta diagonal en X que atraviesa el muro y llega a la columneta."),
        el("P1-X-M-2", 1, "X", "muro_mamposteria", "II", fotos=("1792523534806.jpg",)),
        el("P1-X-M-3", 1, "X", "muro_mamposteria", "I"),
        el("P1-Y-M-4", 1, "Y", "muro_mamposteria", "II", fotos=("1792523632017.jpg",)),
        el("P1-Y-M-5", 1, "Y", "muro_mamposteria", "I", q=0.5, obs="Muro corto con vano de puerta (Q estimado 0,5)."),
        el("P1-Y-M-6", 1, "Y", "muro_mamposteria", "0"),
        el("P2-X-07", 2, "X", "muro_mamposteria", "I"),
        el("P2-Y-08", 2, "Y", "muro_mamposteria", "0"),
    ],
    prevalentes=[
        CondicionPrevalente(
            codigo="vecina_puede_caer",
            categoria="C",
            descripcion=(
                "Muro medianero de la vivienda vecina, de dos pisos, con grietas diagonales "
                "y desplome hacia el lote evaluado."
            ),
            fotos=["1792523243173.jpg"],
        )
    ],
    no_estructural=NoEstructural(
        elementos=[],
        riesgo_caida=False,
        area_aislable=False,
        gas_o_electrico=False,
        nivel="leve",
        perdida_servicios=False,
        medida_inmediata="",
        fotos=[],
    ),
    fotos_generales={"fachada": ["1792523048751.jpg"], "relacion_muro_columna": ["1792523145962.jpg"]},
    version_formulario="2026102101",
    observaciones=OBSERVACION_EJEMPLO,
    origen="odk",
)


class TestCamposUsados(unittest.TestCase):
    def test_campos_usados_existen_en_el_formulario_con_su_tipo(self) -> None:
        por_ruta = {c["ruta"]: c for c in F.campos().values()}
        for ruta, tipo in captura.CAMPOS_USADOS.items():
            with self.subTest(campo=ruta):
                self.assertIn(ruta, por_ruta)
                c = por_ruta[ruta]
                tipo_formulario = f"{c['tipo']} {c['lista']}" if c["lista"] else c["tipo"]
                self.assertEqual(tipo_formulario, tipo)

    def test_toda_pregunta_con_dato_se_lee(self) -> None:
        con_dato = {c["ruta"] for c in F.campos().values() if c["tipo"] not in ("note", "start", "end")}
        self.assertEqual(con_dato, set(captura.CAMPOS_USADOS))

    def test_campos_usados_en_el_xform_publicado(self) -> None:
        tipos = {"text": "string", "select_one": "string", "select_multiple": "string", "integer": "int",
                 "decimal": "decimal", "date": "date", "geopoint": "geopoint", "image": "binary"}
        raiz = ET.parse(XML_PUBLICADO).getroot()
        binds = {b.attrib["nodeset"]: b.attrib.get("type") for b in raiz.iter("{http://www.w3.org/2002/xforms}bind")}
        for ruta, tipo in captura.CAMPOS_USADOS.items():
            base = tipo.split()[0]
            if base in ("group", "repeat"):
                continue
            with self.subTest(campo=ruta):
                self.assertEqual(binds.get(f"/data/{ruta}"), tipos[base])


class TestLeerEjemplos(unittest.TestCase):
    def comparar(self, obtenida: Inspeccion, esperada: Inspeccion) -> None:
        a, b = asdict(obtenida), asdict(esperada)
        self.assertEqual(set(a), set(b))
        for campo, valor in b.items():
            with self.subTest(campo=campo):
                if isinstance(valor, list):
                    self.assertEqual(len(a[campo]), len(valor))
                    for i, (x, y) in enumerate(zip(a[campo], valor), start=1):
                        with self.subTest(entrada=i):
                            self.assertEqual(x, y)
                else:
                    self.assertEqual(a[campo], valor)
        self.assertEqual(obtenida, esperada)

    def test_ejemplos_validos(self) -> None:
        for ruta in (PORTICO, MAMPOSTERIA):
            with self.subTest(ejemplo=ruta.name):
                self.assertEqual(validar_envio(cargar(ruta)), [])

    def test_portico_campo_por_campo(self) -> None:
        self.comparar(leer_envio(PORTICO), ESPERADO_PORTICO)

    def test_mamposteria_campo_por_campo(self) -> None:
        self.comparar(leer_envio(MAMPOSTERIA), ESPERADO_MAMPOSTERIA)

    def test_tipos_de_los_valores(self) -> None:
        i = leer_envio(PORTICO)
        self.assertIs(type(i.edificacion.pisos), int)
        self.assertIs(type(i.edificacion.lat), float)
        self.assertIs(type(i.elementos[0].piso), int)
        self.assertIs(type(i.elementos[3].q), float)
        self.assertIsNone(i.elementos[0].q)
        self.assertIs(i.no_estructural.riesgo_caida, True)

    def test_acepta_ruta_texto_dict_y_envio_suelto(self) -> None:
        por_ruta = leer_envio(PORTICO)
        self.assertEqual(leer_envio(str(PORTICO)), por_ruta)
        self.assertEqual(leer_envio(cargar(PORTICO)), por_ruta)
        self.assertEqual(leer_envio(envio_de(PORTICO)), por_ruta)
        self.assertEqual(validar_envio(envio_de(PORTICO)), [])

    def test_huella_estable_y_sensible(self) -> None:
        h1 = leer_envio(PORTICO).huella()
        self.assertEqual(leer_envio(PORTICO).huella(), h1)
        d = cargar(PORTICO)
        d["value"][0]["elementos"][0]["clase"] = "III"
        self.assertNotEqual(leer_envio(d).huella(), h1)
        # El __id de las entradas de una repetición no forma parte de la inspección.
        d = cargar(PORTICO)
        for e in d["value"][0]["elementos"]:
            e.pop("__id")
        self.assertEqual(leer_envio(d).huella(), h1)

    def test_campos_desconocidos_y_notas_se_ignoran(self) -> None:
        d = cargar(PORTICO)
        e = d["value"][0]
        e["aviso_laboratorio"] = None
        e["condiciones"]["nota_prevalentes"] = None
        e["campo_nuevo"] = {"x": 1}
        e["edificacion"]["otro"] = "y"
        self.assertEqual(leer_envio(d), ESPERADO_PORTICO)


class TestValoresDerivados(unittest.TestCase):
    def leer_tras(self, ruta: Path, mutar: Callable[[dict[str, Any]], None]) -> Inspeccion:
        d = cargar(ruta)
        mutar(d["value"][0])
        return leer_envio(d)

    def test_zona_del_municipio_si_falta(self) -> None:
        def sin_zona(e: dict[str, Any]) -> None:
            e["evento"]["zona_replicas"] = None

        self.assertEqual(self.leer_tras(PORTICO, sin_zona).zona_replicas, "pacifico_centro")
        self.assertEqual(self.leer_tras(MAMPOSTERIA, sin_zona).zona_replicas, "narino_costa")

        def istmina_sin_clave(e: dict[str, Any]) -> None:
            e["edificacion"]["municipio"] = "27361"
            del e["evento"]["zona_replicas"]

        i = self.leer_tras(PORTICO, istmina_sin_clave)
        self.assertEqual((i.zona_replicas, i.edificacion.municipio), ("pacifico_centro", "Istmina"))

        def medellin(e: dict[str, Any]) -> None:
            e["edificacion"].update(departamento="05", municipio="05001")
            e["edificacion"]["ubicacion"]["coordinates"] = [-75.5818, 6.2466, 1495.0]
            e["evento"]["zona_replicas"] = None

        i = self.leer_tras(PORTICO, medellin)
        self.assertEqual(i.zona_replicas, "")
        self.assertEqual((i.edificacion.municipio, i.edificacion.departamento), ("Medellín", "Antioquia"))
        self.assertEqual((i.edificacion.lat, i.edificacion.lon), (6.2466, -75.5818))

    def test_zona_declarada_prevalece(self) -> None:
        def enjambre(e: dict[str, Any]) -> None:
            e["evento"]["zona_replicas"] = "enjambre_choco"

        self.assertEqual(self.leer_tras(PORTICO, enjambre).zona_replicas, "enjambre_choco")

    def test_evaluador_sin_matricula(self) -> None:
        def evaluador(e: dict[str, Any]) -> None:
            e["evaluador"].update(rol="evaluador", matricula=None, entidad=None)

        ev = self.leer_tras(PORTICO, evaluador).evaluador
        self.assertEqual((ev.rol, ev.matricula, ev.entidad), ("evaluador", None, ""))

    def test_servicios_y_booleanos(self) -> None:
        def solo_gas(e: dict[str, Any]) -> None:
            e["no_estructural"].update(ne_servicios="gas", ne_gas_electrico="si")

        ne = self.leer_tras(MAMPOSTERIA, solo_gas).no_estructural
        self.assertEqual((ne.perdida_servicios, ne.gas_o_electrico), (True, True))

        def aislable_sin_riesgo(e: dict[str, Any]) -> None:
            # ne_area_aislable solo cuenta si hay riesgo de caída.
            e["no_estructural"]["ne_area_aislable"] = "si"

        self.assertIs(self.leer_tras(MAMPOSTERIA, aislable_sin_riesgo).no_estructural.area_aislable, False)

    def test_identificador_desde_meta_y_version_opcional(self) -> None:
        def sin_id(e: dict[str, Any]) -> None:
            del e["__id"]
            del e["__system"]

        i = self.leer_tras(PORTICO, sin_id)
        self.assertEqual(i.id, "uuid:3f6b2c1e-8a4d-4c7e-9b1f-2d5e6a7c8b90")
        self.assertEqual(i.version_formulario, "")

    def test_varios_envios(self) -> None:
        d = cargar(PORTICO)
        d["value"].append(envio_de(MAMPOSTERIA))
        self.assertEqual(validar_envio(d), [])
        self.assertEqual(leer_envios(d), [ESPERADO_PORTICO, ESPERADO_MAMPOSTERIA])
        with self.assertRaises(ErrorEnvio) as ctx:
            leer_envio(d)
        self.assertIn("2 envíos", ctx.exception.errores[0])
        d["value"][1]["elementos"][0]["clase"] = "VI"
        errores = validar_envio(d)
        self.assertEqual(len(errores), 1)
        self.assertTrue(errores[0].startswith("value #2: elementos #1.clase"))
        with self.assertRaises(ErrorEnvio) as ctx:
            leer_envios(d)
        self.assertEqual(ctx.exception.errores, errores)


class TestValidacion(unittest.TestCase):
    def errores_tras(self, mutar: Callable[[dict[str, Any]], None], ruta: Path = PORTICO) -> list[str]:
        d = cargar(ruta)
        mutar(d["value"][0])
        return validar_envio(d)

    def assertHayError(self, errores: list[str], *fragmentos: str) -> None:
        self.assertTrue(
            any(all(f in e for f in fragmentos) for e in errores),
            f"Ningún error contiene {fragmentos}: {errores}",
        )

    def test_campos_faltantes(self) -> None:
        errores = self.errores_tras(lambda e: e["edificacion"].pop("sistema"))
        self.assertEqual(errores, ["edificacion.sistema: falta el dato (campo obligatorio)"])
        errores = self.errores_tras(lambda e: e["evaluador"].update(evaluador_id=None))
        self.assertEqual(errores, ["evaluador.evaluador_id: falta el dato (campo obligatorio)"])
        errores = self.errores_tras(lambda e: e["evento"].update(fecha_inspeccion="  "))
        self.assertEqual(errores, ["evento.fecha_inspeccion: falta el dato (campo obligatorio)"])
        errores = self.errores_tras(lambda e: e["elementos"][2].pop("clase"))
        self.assertEqual(errores, ["elementos #3.clase: falta el dato (campo obligatorio)"])
        errores = self.errores_tras(lambda e: e.pop("evento"))
        self.assertEqual(errores, ["evento: falta el grupo"])
        errores = self.errores_tras(lambda e: e.pop("no_estructural"))
        self.assertEqual(errores, ["no_estructural: falta el grupo"])
        errores = self.errores_tras(lambda e: e["no_estructural"].pop("ne_nivel"))
        self.assertEqual(errores, ["no_estructural.ne_nivel: falta el dato (campo obligatorio)"])

        def sin_identificador(e: dict[str, Any]) -> None:
            del e["__id"]
            del e["meta"]

        self.assertHayError(self.errores_tras(sin_identificador), "__id", "instanceID")

        def sin_aislable(e: dict[str, Any]) -> None:
            e["no_estructural"]["ne_area_aislable"] = None

        self.assertEqual(
            self.errores_tras(sin_aislable), ["no_estructural.ne_area_aislable: falta el dato (campo obligatorio)"]
        )

    def test_clase_invalida(self) -> None:
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(clase="VI")), "elementos #1.clase", "'VI'")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(clase="ii")), "elementos #1.clase", "'ii'")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][7].update(clase=0)), "elementos #8.clase", "texto")
        self.assertHayError(
            self.errores_tras(lambda e: e["condiciones"]["prevalentes"][0].update(prevalente_categoria="B"), MAMPOSTERIA),
            "condiciones.prevalentes #1.prevalente_categoria",
            "'B'",
        )

    def test_direccion_invalida(self) -> None:
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][1].update(direccion="Z")), "elementos #2.direccion", "'Z'")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][1].update(direccion="x")), "elementos #2.direccion")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][1].update(direccion=None)), "elementos #2.direccion", "falta")

    def test_coordenadas_ausentes_o_invalidas(self) -> None:
        def con_ubicacion(valor: Any) -> list[str]:
            return self.errores_tras(lambda e: e["edificacion"].update(ubicacion=valor))

        self.assertHayError(con_ubicacion(None), "edificacion.ubicacion", "faltan las coordenadas")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].pop("ubicacion")), "edificacion.ubicacion", "faltan")
        self.assertHayError(con_ubicacion({"type": "Point", "coordinates": []}), "edificacion.ubicacion", "faltan las coordenadas")
        self.assertHayError(con_ubicacion({"type": "Point"}), "edificacion.ubicacion", "faltan las coordenadas")
        self.assertHayError(con_ubicacion({"type": "Point", "coordinates": ["-76.6", "5.7"]}), "edificacion.ubicacion")
        self.assertHayError(con_ubicacion("5.68351 -76.63902 43.0 4.8"), "edificacion.ubicacion", "GeoJSON")
        # Latitud y longitud invertidas: el punto cae fuera de Colombia.
        self.assertHayError(con_ubicacion({"type": "Point", "coordinates": [5.68351, -76.63902]}), "fuera de Colombia")
        self.assertHayError(con_ubicacion({"type": "Point", "coordinates": [0.0, 0.0, 0.0]}), "fuera de Colombia")
        self.assertHayError(con_ubicacion({"type": "Point", "coordinates": [-200.0, 5.0]}), "fuera de rango")

    def test_pisos_y_elementos(self) -> None:
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(piso=4)), "elementos #1.piso", "supera", "(3)")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(piso=0)), "elementos #1.piso")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(pisos=0)), "edificacion.pisos")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(pisos=61)), "edificacion.pisos")

        def repetido(e: dict[str, Any]) -> None:
            e["elementos"][2] = copy.deepcopy(e["elementos"][0])

        self.assertHayError(self.errores_tras(repetido), "elementos #3", "'P1-X-C-A1'", "elementos #1")

    def test_tipos_de_dato(self) -> None:
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(pisos="3")), "edificacion.pisos", "entero")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(pisos=2.5)), "edificacion.pisos", "entero")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(pisos=True)), "edificacion.pisos", "entero")
        self.assertEqual(self.errores_tras(lambda e: e["edificacion"].update(pisos=3.0)), [])
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(q=-1)), "elementos #1.q")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(q="1.5")), "elementos #1.q", "número")
        self.assertHayError(
            self.errores_tras(lambda e: e["evento"].update(fecha_inspeccion="21/10/2026")), "evento.fecha_inspeccion", "AAAA-MM-DD"
        )
        self.assertHayError(
            self.errores_tras(lambda e: e["evento"].update(fecha_inspeccion="2026-02-30")), "evento.fecha_inspeccion", "válida"
        )
        self.assertHayError(self.errores_tras(lambda e: e["evaluador"].update(evaluador_nombre=7)), "evaluador.evaluador_nombre", "texto")
        self.assertHayError(self.errores_tras(lambda e: e.update(elementos={"piso": 1})), "elementos", "lista")
        self.assertHayError(self.errores_tras(lambda e: e.update(edificacion=[])), "edificacion", "objeto")

    def test_codigos_fuera_de_las_listas(self) -> None:
        self.assertHayError(self.errores_tras(lambda e: e["evaluador"].update(rol="revisor")), "evaluador.rol", "'revisor'")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(municipio="11001")), "edificacion.municipio", "'11001'")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(municipio=27001)), "edificacion.municipio", "texto")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(uso="hospital")), "edificacion.uso")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(sistema="portico")), "edificacion.sistema")
        self.assertHayError(self.errores_tras(lambda e: e["edificacion"].update(epoca="1990")), "edificacion.epoca")
        self.assertHayError(self.errores_tras(lambda e: e["evento"].update(zona_replicas="pacifico")), "evento.zona_replicas")
        self.assertHayError(self.errores_tras(lambda e: e["elementos"][0].update(tipo="columna")), "elementos #1.tipo")
        self.assertHayError(
            self.errores_tras(lambda e: e["no_estructural"]["ne_elementos"][1].update(ne_nivel_elemento="grave")),
            "no_estructural.ne_elementos #2.ne_nivel_elemento",
        )
        self.assertHayError(
            self.errores_tras(lambda e: e["edificacion"].update(departamento="52")), "edificacion.departamento", "27001"
        )

    def test_coherencia_de_las_respuestas(self) -> None:
        self.assertHayError(
            self.errores_tras(lambda e: e["condiciones"].update(hay_prevalentes="si")),
            "condiciones.prevalentes",
            "ninguna condición",
        )
        self.assertHayError(
            self.errores_tras(lambda e: e["condiciones"].update(hay_prevalentes="no"), MAMPOSTERIA),
            "condiciones.prevalentes",
            "hay_prevalentes",
        )
        self.assertHayError(
            self.errores_tras(lambda e: e["no_estructural"].update(ne_riesgo_caida="no")),
            "no_estructural.ne_riesgo_caida",
            "pueden caer",
        )
        for servicios, fragmento in (("ninguno agua", "«ninguno»"), ("luz", "'luz'"), ("agua agua", "repetidas"), ("", "falta")):
            with self.subTest(ne_servicios=servicios):
                self.assertHayError(
                    self.errores_tras(lambda e: e["no_estructural"].update(ne_servicios=servicios)),
                    "no_estructural.ne_servicios",
                    fragmento,
                )

    def test_varios_errores_a_la_vez(self) -> None:
        def varios(e: dict[str, Any]) -> None:
            e["edificacion"]["ubicacion"] = None
            e["elementos"][0]["clase"] = "VI"
            e["elementos"][1]["direccion"] = "Z"
            del e["evaluador"]["rol"]

        errores = self.errores_tras(varios)
        self.assertEqual(len(errores), 4, errores)
        for fragmento in ("edificacion.ubicacion", "elementos #1.clase", "elementos #2.direccion", "evaluador.rol"):
            self.assertHayError(errores, fragmento)

    def test_leer_envio_lanza_error_con_la_lista(self) -> None:
        d = cargar(PORTICO)
        d["value"][0]["elementos"][4]["clase"] = "VII"
        d["value"][0]["edificacion"]["ubicacion"] = None
        with self.assertRaises(ErrorEnvio) as ctx:
            leer_envio(d)
        self.assertEqual(ctx.exception.errores, validar_envio(d))
        self.assertEqual(len(ctx.exception.errores), 2)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIn("elementos #5.clase", str(ctx.exception))

    def test_lo_que_revisa_el_motor_no_es_error_de_captura(self) -> None:
        def sin_foto_ni_matricula(e: dict[str, Any]) -> None:
            e["elementos"][0]["foto"] = None  # clase II sin fotografía → alerta foto_faltante
            e["evaluador"]["matricula"] = None  # ingeniero sin matrícula → alerta ingeniero_sin_matricula
            e["elementos"][2]["tipo"] = "muro_tierra"  # tipo ajeno al sistema → alerta del motor
            e["edificacion"]["foto_fachada"] = None

        d = cargar(PORTICO)
        sin_foto_ni_matricula(d["value"][0])
        self.assertEqual(validar_envio(d), [])
        i = leer_envio(d)
        self.assertEqual(i.elementos[0].fotos, [])
        self.assertIsNone(i.evaluador.matricula)
        self.assertEqual(i.elementos[2].tipo, "muro_tierra")
        self.assertEqual(i.fotos_generales, {})
        d["value"][0]["elementos"] = []
        self.assertEqual(leer_envio(d).elementos, [])

    def test_documentos_no_validos(self) -> None:
        self.assertEqual(validar_envio([]), ["el envío debe ser un objeto JSON, no lista"])  # type: ignore[arg-type]
        self.assertEqual(validar_envio({"value": []}), ["value: la respuesta OData no trae envíos"])
        self.assertHayError(validar_envio({"value": {}}), "value", "lista")
        self.assertHayError(validar_envio({"value": [3]}), "objeto JSON")
        with self.assertRaises(TypeError):
            leer_envio(3)  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as tmp:
            mal = Path(tmp) / "mal.json"
            mal.write_text("{ no es json", encoding="utf-8")
            with self.assertRaises(ErrorEnvio) as ctx:
                leer_envio(mal)
            self.assertIn("mal.json", ctx.exception.errores[0])
            lista = Path(tmp) / "lista.json"
            lista.write_text("[]", encoding="utf-8")
            with self.assertRaises(ErrorEnvio):
                leer_envio(lista)
            # Un archivo guardado con BOM (editores de Windows) se lee igual.
            con_bom = Path(tmp) / "bom.json"
            con_bom.write_bytes(b"\xef\xbb\xbf" + PORTICO.read_bytes())
            self.assertEqual(leer_envio(con_bom), ESPERADO_PORTICO)



class PruebaRestriccionesQueRepiteLaCaptura(unittest.TestCase):
    """Restricciones del formulario que la API de ODK Central no aplica y que la captura vuelve a revisar."""

    def test_fecha_posterior_a_la_recepcion(self):
        d = cargar(PORTICO)  # recibido el 2026-10-21T15:28:52Z = 10:28 en Colombia
        d["value"][0]["evento"]["fecha_inspeccion"] = "2026-10-22"
        errores = validar_envio(d)
        self.assertEqual(len(errores), 1)
        self.assertTrue(errores[0].startswith("evento.fecha_inspeccion: la fecha 2026-10-22 es posterior a la recepción"))
        self.assertIn("(2026-10-21, hora de Colombia)", errores[0])
        d["value"][0]["evento"]["fecha_inspeccion"] = "2026-10-21"  # el mismo día de la recepción
        self.assertEqual(validar_envio(d), [])

    def test_recepcion_de_madrugada_en_utc(self):
        # 2026-10-22T03:00Z son las 22:00 del 21 en Colombia: el 22 todavía es futuro.
        d = cargar(PORTICO)
        d["value"][0]["__system"]["submissionDate"] = "2026-10-22T03:00:00.000Z"
        d["value"][0]["evento"]["fecha_inspeccion"] = "2026-10-22"
        self.assertEqual(len(validar_envio(d)), 1)
        self.assertEqual(captura.dia_de_recepcion({"submissionDate": "2026-10-22T03:00:00.000Z"}).isoformat(), "2026-10-21")

    def test_sin_recepcion_se_compara_con_hoy(self):
        d = cargar(PORTICO)
        del d["value"][0]["__system"]
        d["value"][0]["evento"]["fecha_inspeccion"] = "2999-01-01"
        (error,) = validar_envio(d)
        self.assertIn("posterior a hoy", error)

    def test_el_nudo_no_lleva_q(self):
        d = cargar(PORTICO)
        nudo = next(i for i, e in enumerate(d["value"][0]["elementos"], start=1) if e["tipo"] == "nudo")
        d["value"][0]["elementos"][nudo - 1]["q"] = 1.0
        self.assertEqual(validar_envio(d), [f"elementos #{nudo}.q: el nudo no entra en R (peso 0) y no lleva Q: deje el campo vacío"])

    def test_entero_enorme_es_un_error_legible(self):
        d = cargar(PORTICO)
        d["value"][0]["elementos"][0]["q"] = 10**400
        (error,) = validar_envio(d)
        self.assertTrue(error.startswith("elementos #1.q: debe ser un número finito"))
        self.assertLess(len(error), 120)  # el valor va recortado
        d["value"][0]["elementos"][0]["q"] = None
        d["value"][0]["edificacion"]["pisos"] = 10**400
        self.assertTrue(any(e.startswith("edificacion.pisos: debe ser un número entero finito") for e in validar_envio(d)))

    def test_archivo_que_no_esta_en_utf8(self):
        texto = PORTICO.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "envio_cp1252.json"
            ruta.write_bytes(texto.encode("cp1252"))
            with self.assertRaises(ErrorEnvio) as ctx:
                leer_envio(ruta)
            (error,) = ctx.exception.errores
            self.assertTrue(error.startswith("envio_cp1252.json: el archivo no está en UTF-8"))
            with self.assertRaises(ErrorEnvio) as ctx:
                leer_envio(Path(tmp) / "no_existe.json")
            self.assertIn("no se pudo leer el archivo", ctx.exception.errores[0])

    def test_separar_una_respuesta_con_varios_envios(self):
        d = cargar(PORTICO)
        d["value"].append(envio_de(MAMPOSTERIA))
        partes = captura.separar_envios(d)
        self.assertEqual(len(partes), 2)
        self.assertEqual([p["@odata.context"] for p in partes], [d["@odata.context"]] * 2)
        self.assertEqual([leer_envio(p) for p in partes], [ESPERADO_PORTICO, ESPERADO_MAMPOSTERIA])
        self.assertEqual(captura.separar_envios(cargar(PORTICO)), [cargar(PORTICO)])
        with self.assertRaises(ErrorEnvio) as ctx:
            leer_envio(d)
        self.assertIn("procese cada uno por separado", ctx.exception.errores[0])


if __name__ == "__main__":
    unittest.main()
