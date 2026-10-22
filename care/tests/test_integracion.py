# SPDX-License-Identifier: GPL-3.0-or-later
"""Pruebas de extremo a extremo del prototipo de laboratorio pre-CaRe v0-lab (pipeline y CLI).

Los valores esperados de cada caso de ``care/casos/laboratorio`` están en
``esperados.json``, calculados a mano con las tablas v0-lab (su campo
«calculo» escribe la aritmética de R y la lectura de la matriz). Las pruebas
corren cada caso por la captura y el motor y lo comparan con esos valores,
corren la campaña completa en un directorio temporal (base SQLite, documentos,
CSV, GeoJSON, tablero y reporte), prueban la línea de órdenes con subprocess y
usan la tabla eta derivada de fall_n en una corrida. Las que compilan PDF se
saltan si no hay XeLaTeX; la que genera el XLSForm, si no hay openpyxl.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

import precare
from precare import calibracion, captura, coherencia, decision, documentos, formulario, pipeline, plataforma, replicas, revision
from precare.capacidad import TIPOS_EC3, r_jbdpa_ec3
from precare.modelo import SEVERIDADES_ALERTA, Evaluador
from precare.tablas import ErrorTablas, cargar_tablas
from tests import util

CASOS = util.CASOS_LABORATORIO
ESPERADOS = json.loads((CASOS / "esperados.json").read_text(encoding="utf-8"))
ESP_CASOS: dict = ESPERADOS["casos"]
ESP_CAMPANA: dict = ESPERADOS["campana"]
REVISIONES: list = ESPERADOS["revisiones"]
TABLAS = cargar_tablas()
ZONAS = replicas.cargar_zonas()
DERIVADA = util.RAIZ_CARE / "tablas" / "derivadas" / "eta_falln_thesis.csv"
HAY_XELATEX = documentos.encontrar_xelatex() is not None
HAY_PDFTOTEXT = documentos.encontrar_pdftotext() is not None
HAY_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
ACEPTADOS = {n: e for n, e in ESP_CASOS.items() if e["aceptado"]}
REVISADOS = {r["caso"]: r for r in REVISIONES}


def archivos_de_casos() -> list[Path]:
    return sorted(p for p in CASOS.glob("*.json") if p.name != "esperados.json")


def envio_de(caso: str) -> dict:
    return json.loads((CASOS / f"{caso}.json").read_text(encoding="utf-8"))


def categoria_final(caso: str) -> str:
    return REVISADOS[caso]["esperado"]["categoria_final"] if caso in REVISADOS else ESP_CASOS[caso]["categoria"]


def normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", texto)).strip()


def correr_cli(*args: str, timeout: float = 600.0) -> subprocess.CompletedProcess:
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "-m", "precare", *args],
        cwd=util.RAIZ_CARE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=entorno,
        timeout=timeout,
        check=False,
    )


def evaluar_caso(caso: str, tablas=TABLAS):
    """Inspección y ficha de un caso con el nivel de réplicas de su fecha y el reloj del envío."""
    insp = captura.leer_envio(CASOS / f"{caso}.json")
    niveles = replicas.niveles_en_fecha(ZONAS, insp.fecha)
    res = decision.evaluar(insp, tablas, niveles, ahora=ESP_CASOS[caso]["calculado_en"])
    return insp, res


class PruebaCasosDeLaboratorio(unittest.TestCase):
    """Cada caso por la captura y el motor, contra los valores calculados a mano."""

    def test_al_menos_16_casos_y_todos_con_valor_esperado(self):
        nombres = {p.stem for p in archivos_de_casos()}
        self.assertGreaterEqual(len(nombres), 16)
        self.assertEqual(nombres, set(ESP_CASOS))
        for nombre, e in ESP_CASOS.items():
            with self.subTest(caso=nombre):
                self.assertEqual(e["archivo"], f"{nombre}.json")
                self.assertTrue(e["calculo"].strip())

    def test_cobertura_pedida(self):
        acept = list(ACEPTADOS.values())
        self.assertEqual({e["categoria"] for e in acept if e["causa"] == "R"}, {"A", "B", "C", "D"})
        # Escalamiento por uso esencial: la matriz da una categoría y la de R es la siguiente.
        matriz = {(b, n): TABLAS.categoria_por_banda(b, n) for b in ("leve", "ligero", "moderado", "severo") for n in ("bajo", "medio", "alto")}
        escalados = [
            n for n, e in ACEPTADOS.items()
            if e["banda"] in ("leve", "ligero", "moderado", "severo")
            and "ABCD".index(e["categoria_r"]) == "ABCD".index(matriz[(e["banda"], e["nivel_replicas"])]) + 1
            and e["causa"] == "R"
        ]
        self.assertTrue(escalados)
        nombres = {n: envio_de(n)["value"][0] for n in ESP_CASOS}
        no_estructural = {n: v["no_estructural"] for n, v in nombres.items()}
        caida = [(n, no_estructural[n]["ne_area_aislable"], ACEPTADOS[n]["categoria_no_estructural"])
                 for n in ACEPTADOS if no_estructural[n]["ne_riesgo_caida"] == "si"]
        self.assertIn("si", [a for _, a, _ in caida])
        self.assertIn("no", [a for _, a, _ in caida])
        for n, aislable, cat in caida:
            self.assertEqual(cat, "B" if aislable == "si" else "C", n)
            self.assertTrue(ACEPTADOS[n]["con_medida_inmediata"], n)
        self.assertTrue(any(no_estructural[n]["ne_gas_electrico"] == "si" for n in ACEPTADOS))
        prevalentes = {n: [p["prevalente_codigo"] for p in v["condiciones"]["prevalentes"]] for n, v in nombres.items()}
        self.assertTrue(any("inclinacion" in prevalentes[n] and ACEPTADOS[n]["banda"] == "leve" for n in ACEPTADOS))
        self.assertTrue(any(
            "fuera_del_plano" in prevalentes[n] and nombres[n]["edificacion"]["sistema"] == "mamposteria_confinada" for n in ACEPTADOS
        ))
        self.assertTrue(any(
            nombres[n]["edificacion"]["sistema"] == "portico_cr_relleno" and not nombres[n]["edificacion"]["foto_relacion_muro_columna"]
            for n in ACEPTADOS
        ))
        self.assertTrue(any("foto_faltante" in e["alertas"] for e in acept))
        self.assertTrue(any(e["direccion_critica"] == "Y" for e in acept))
        self.assertTrue(any(e["causa"] == "margen_tipologia" and nombres[n]["edificacion"]["sistema"] == "bahareque" for n, e in ACEPTADOS.items()))
        self.assertTrue(any("zona_sin_nivel" in e["alertas"] for e in acept))
        self.assertTrue(any(not e["aceptado"] for e in ESP_CASOS.values()))
        por_edificacion: dict[str, set[str]] = {}
        for e in acept:
            por_edificacion.setdefault(e["edificacion_id"], set()).add(e["fecha"])
        self.assertTrue(any(len(fechas) >= 2 for fechas in por_edificacion.values()))
        departamentos = {e["municipio_divipola"][:2] for e in acept}
        self.assertLessEqual({"27", "52"}, departamentos)

    def test_coordenadas_cerca_de_las_cabeceras(self):
        for nombre in ACEPTADOS:
            with self.subTest(caso=nombre):
                insp = captura.leer_envio(CASOS / f"{nombre}.json")
                cabecera = formulario.MUNICIPIOS[insp.edificacion.municipio_divipola]
                self.assertLess(abs(insp.edificacion.lat - cabecera.lat), 0.01)
                self.assertLess(abs(insp.edificacion.lon - cabecera.lon), 0.01)

    def test_nivel_de_replicas_en_la_fecha_de_cada_caso(self):
        for clave, n in ESPERADOS["niveles_replicas"].items():
            with self.subTest(clave=clave):
                if not n["zona"]:
                    self.assertIsNone(replicas.zona_de_municipio(ZONAS, "05001"))
                    continue
                nivel, detalle = replicas.nivel_zona(ZONAS[n["zona"]], n["fecha"])
                self.assertEqual(nivel, n["nivel"])
                if n["probabilidad"] is not None:
                    self.assertAlmostEqual(detalle["probabilidad"], n["probabilidad"], places=6)
                    self.assertAlmostEqual(detalle["numero_esperado"], n["numero_esperado"], places=6)
                    self.assertEqual((detalle["t1_dias"], detalle["t2_dias"]), (n["t1_dias"], n["t2_dias"]))
        for nombre, e in ACEPTADOS.items():
            with self.subTest(caso=nombre):
                self.assertEqual(ESPERADOS["niveles_replicas"][e["clave_nivel"]]["nivel"], e["nivel_replicas"])

    def test_cada_caso_contra_esperados(self):
        for nombre, e in ACEPTADOS.items():
            with self.subTest(caso=nombre):
                insp, res = evaluar_caso(nombre)
                self.assertEqual((insp.id, insp.edificacion.id, insp.fecha), (e["inspeccion_id"], e["edificacion_id"], e["fecha"]))
                self.assertEqual(insp.zona_replicas, e["zona"])
                self.assertEqual(
                    [(p.piso, p.direccion, p.n_elementos, p.q_total) for p in res.r_por_piso],
                    [(p["piso"], p["direccion"], p["n_elementos"], p["q_total"]) for p in e["r_por_piso"]],
                )
                for obtenido, esperado in zip(res.r_por_piso, e["r_por_piso"]):
                    self.assertAlmostEqual(obtenido.r, esperado["r"], delta=1e-9)
                self.assertAlmostEqual(res.r_min, e["r_min"], delta=1e-9)
                campos = (
                    "piso_critico", "direccion_critica", "banda", "nivel_replicas", "categoria_r", "categoria_prevalentes",
                    "categoria_no_estructural", "categoria", "causa", "prioridad", "requiere_segundo_nivel",
                    "aviso_provisional", "estado", "calculado_en",
                )
                self.assertEqual({c: getattr(res, c) for c in campos}, {c: e[c] for c in campos})
                self.assertEqual(sorted(a.codigo for a in res.alertas), e["alertas"])
                for a in res.alertas:
                    self.assertEqual(a.severidad, coherencia.CODIGOS_ALERTA[a.codigo])
                self.assertEqual(bool(res.medida_inmediata.strip()), e["con_medida_inmediata"])
                self.assertEqual((res.version_tablas, res.version_protocolo), ("v0-lab", precare.VERSION_PROTOCOLO))
                self.assertEqual(res.huella_entrada, insp.huella())
                ev = insp.evaluador
                self.assertEqual((ev.nombre, ev.rol, ev.matricula), (e["firma"]["nombre"], e["firma"]["rol"], e["firma"]["matricula"]))

    def test_envio_invalido_rechazado_con_errores_legibles(self):
        for nombre, e in ESP_CASOS.items():
            if e["aceptado"]:
                continue
            with self.subTest(caso=nombre):
                errores = captura.validar_envio(envio_de(nombre))
                self.assertEqual(len(errores), e["n_errores"])
                texto = "\n".join(errores)
                for fragmento in e["errores_contienen"]:
                    self.assertIn(fragmento, texto)
                with self.assertRaises(captura.ErrorEnvio):
                    captura.leer_envio(CASOS / f"{nombre}.json")

    def test_ec3_coincide_en_los_grupos_de_concreto(self):
        """R de los grupos con tipos de la Ec. 3 y Q por defecto, verificado con la fórmula cerrada."""
        verificados = 0
        for nombre in ACEPTADOS:
            insp = captura.leer_envio(CASOS / f"{nombre}.json")
            grupos: dict[tuple[int, str], list] = {}
            for el in insp.elementos:
                if el.tipo != "nudo":
                    grupos.setdefault((el.piso, el.direccion), []).append(el)
            r_obtenido = {(p.piso, p.direccion): p.r for p in evaluar_caso(nombre)[1].r_por_piso}
            for clave, elementos in grupos.items():
                q_ok = all(el.q is None or el.q == TABLAS.peso(el.tipo) for el in elementos)
                if not elementos or not q_ok or any(el.tipo not in TIPOS_EC3 for el in elementos):
                    continue
                conteos: dict[str, dict[str, int]] = {}
                for el in elementos:
                    conteos.setdefault(el.tipo, Counter())[el.clase] += 1
                with self.subTest(caso=nombre, grupo=clave):
                    self.assertAlmostEqual(r_jbdpa_ec3({t: dict(c) for t, c in conteos.items()}), r_obtenido[clave], delta=1e-12)
                    verificados += 1
        self.assertGreater(verificados, 40)

    def test_la_explicacion_del_motor_cita_r_la_banda_y_el_nivel(self):
        """La explicación que escribe el motor (no el texto de esperados.json) cita R, la banda y el nivel esperados."""
        for nombre, e in ACEPTADOS.items():
            with self.subTest(caso=nombre):
                _, res = evaluar_caso(nombre)
                texto = " ".join(res.explicacion)
                if e["r_min"] is None:
                    self.assertIn("no se puede calcular R", texto)
                    continue
                r_txt = f"{e['r_min']:.3f}".replace(".", ",")
                self.assertIn(f"R = {r_txt}", texto)
                self.assertIn(f"la banda de daño es «{e['banda']}»", texto)
                self.assertIn(f"con nivel «{e['nivel_replicas']}»", texto)


class PruebaProcesarEnvio(unittest.TestCase):
    """``pipeline.procesar_envio`` con una base temporal (sin compilar PDF)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.conn = plataforma.abrir(self.dir / "base.sqlite")
        self.addCleanup(self.conn.close)

    def procesar(self, origen, niveles=None, tablas=TABLAS, docs=True, ahora=None):
        caso = Path(origen).stem if not isinstance(origen, dict) else "en_memoria"
        ahora = ahora or ESP_CASOS.get(caso, {}).get("calculado_en") or "2026-10-21T10:00:00-05:00"
        return pipeline.procesar_envio(
            origen, tablas, niveles, self.conn, self.dir / "docs" / caso if docs else None, compilar=False, ahora=ahora, zonas=ZONAS
        )

    def contar(self, tabla: str) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {tabla}").fetchone()[0]

    def test_caso_c_registrado_con_documentos(self):
        r = self.procesar(CASOS / "caso_03_c_por_r.json")
        self.assertTrue(r["aceptado"], r["errores"])
        e = ESP_CASOS["caso_03_c_por_r"]
        self.assertEqual((r["resultado"].categoria, r["resultado"].estado), (e["categoria"], e["estado"]))
        ficha = plataforma.obtener_ficha(self.conn, r["ids"]["ficha_id"])
        self.assertEqual((ficha["categoria"], ficha["estado"], ficha["version_tablas"]), ("C", "en_revision", "v0-lab"))
        self.assertIsNotNone(ficha["actividad_id"])
        actividad = self.conn.execute("SELECT * FROM actividad_replicas WHERE id = ?", (ficha["actividad_id"],)).fetchone()
        self.assertEqual((actividad["zona_id"], actividad["nivel"], actividad["vigencia_desde"]), ("narino_costa", "bajo", "2026-10-21"))
        self.assertAlmostEqual(json.loads(actividad["parametros"])["probabilidad"], ESPERADOS["niveles_replicas"]["narino_costa@2026-10-21"]["probabilidad"], places=6)
        tipos = sorted(f["tipo"] for f in self.conn.execute("SELECT tipo FROM documento WHERE ficha_id = ?", (r["ids"]["ficha_id"],)))
        self.assertEqual(tipos, ["aviso", "ficha", "informe"])  # C en revisión: rige el aviso provisional
        for tipo in ("ficha", "informe", "aviso"):
            doc = r["documentos"][tipo]
            self.assertTrue(Path(doc["tex"]).is_file())
            self.assertIsNone(doc["pdf"])
        tex = Path(r["documentos"]["aviso"]["tex"]).read_text(encoding="utf-8")
        self.assertIn("NO OCUPAR", tex)
        self.assertEqual(set(r["tiempos_s"]), {"captura", "replicas", "motor", "plataforma", "ficha", "informe", "aviso", "total"})

    def test_envio_rechazado_no_toca_la_plataforma(self):
        r = self.procesar(CASOS / "caso_16_envio_invalido.json")
        self.assertFalse(r["aceptado"])
        self.assertEqual(len(r["errores"]), ESP_CASOS["caso_16_envio_invalido"]["n_errores"])
        self.assertIsNone(r["resultado"])
        self.assertEqual(self.contar("inspeccion"), 0)
        self.assertEqual(self.contar("ficha_decision"), 0)

    def test_volver_a_procesar_el_mismo_envio_no_duplica(self):
        primero = self.procesar(CASOS / "caso_01_a_por_r.json")
        segundo = self.procesar(CASOS / "caso_01_a_por_r.json")
        self.assertFalse(primero["ids"]["existente"])
        self.assertTrue(segundo["ids"]["existente"])
        self.assertEqual(primero["ids"]["ficha_id"], segundo["ids"]["ficha_id"])
        self.assertEqual(self.contar("ficha_decision"), 1)
        self.assertEqual(self.contar("documento"), 2)  # ficha e informe (A emitida: sin aviso), mismas huellas

    def test_fecha_anterior_al_sismo(self):
        datos = envio_de("caso_01_a_por_r")
        datos["value"][0]["evento"]["fecha_inspeccion"] = "2026-08-01"
        r = self.procesar(datos)
        self.assertFalse(r["aceptado"])
        self.assertIn("anterior al sismo principal", r["errores"][0])
        self.assertEqual(self.contar("inspeccion"), 0)

    def test_evento_desconocido(self):
        # Con una zona de la tabla, el evento debe ser el de la zona: se rechaza al asignar el nivel de réplicas.
        datos = envio_de("caso_01_a_por_r")
        datos["value"][0]["evento"]["evento_id"] = "LAB-EVENTO-SIN-REGISTRO"
        r = self.procesar(datos)
        self.assertFalse(r["aceptado"])
        self.assertEqual(r["fase_rechazo"], "replicas")
        self.assertTrue(r["errores"][0].startswith("evento.evento_id: la inspección es del evento LAB-EVENTO-SIN-REGISTRO"))
        self.assertIsNone(r["resultado"])
        # Sin zona (Medellín), el motor calcula y es la plataforma la que no encuentra el evento.
        datos = envio_de("caso_15_zona_sin_nivel")
        datos["value"][0]["evento"]["evento_id"] = "LAB-EVENTO-SIN-REGISTRO"
        r = self.procesar(datos)
        self.assertFalse(r["aceptado"])
        self.assertEqual(r["fase_rechazo"], "plataforma")
        self.assertTrue(r["errores"][0].startswith("plataforma:"))
        self.assertIsNotNone(r["resultado"])  # el motor sí calculó; la plataforma no la guardó
        self.assertEqual(self.contar("ficha_decision"), 0)

    def test_nivel_fijado_por_el_equipo(self):
        # caso_01: R = 0,9125 (ligero); con nivel alto fijado por el equipo, ligero × alto = B.
        r = self.procesar(CASOS / "caso_01_a_por_r.json", niveles={"pacifico_centro": "alto"})
        self.assertEqual((r["resultado"].nivel_replicas, r["resultado"].categoria), ("alto", "B"))
        self.assertEqual(r["nivel"]["fuente"], "equipo")
        actividad = self.conn.execute("SELECT nivel, vigencia_hasta FROM actividad_replicas").fetchone()
        self.assertEqual((actividad["nivel"], actividad["vigencia_hasta"]), ("alto", None))

    def test_zona_sin_nivel_queda_sin_actividad(self):
        r = self.procesar(CASOS / "caso_15_zona_sin_nivel.json")
        self.assertTrue(r["aceptado"], r["errores"])
        self.assertIsNone(r["ids"]["actividad_id"])
        self.assertEqual(self.contar("actividad_replicas"), 0)

    def test_revision_registrada_y_documentos_emitidos(self):
        r = self.procesar(CASOS / "caso_09_inclinacion_r_alto.json")
        plan = REVISADOS["caso_09_inclinacion_r_alto"]
        rev = pipeline.aplicar_revision(
            self.conn, r["ids"]["ficha_id"], r["inspeccion"], r["resultado"], Evaluador(**plan["revisor"]),
            plan["categoria_revisor"], plan["concepto"], plan["fecha"], TABLAS, self.dir / "docs" / "revisada", compilar=False,
        )
        esperado = plan["esperado"]
        self.assertEqual(rev["registro"]["categoria_final"], esperado["categoria_final"])
        ficha = plataforma.obtener_ficha(self.conn, r["ids"]["ficha_id"])
        self.assertEqual(
            (ficha["categoria"], ficha["prioridad"], ficha["estado"], ficha["aviso_provisional"]),
            (esperado["categoria_final"], esperado["prioridad_final"], "emitida", False),
        )
        self.assertEqual(ficha["categoria_evaluador"], "C")
        self.assertIsNone(rev["documentos"]["aviso"]["tex"])  # emitida: ya no corresponde aviso
        tex = Path(rev["documentos"]["ficha"]["tex"]).read_text(encoding="utf-8")
        self.assertIn("Categoría D: No ocupar", tex)
        self.assertIn("revisión registrada en la plataforma; ficha emitida", tex)


class PruebaCampanaCompleta(unittest.TestCase):
    """La campaña de laboratorio completa en un directorio temporal (sin compilar PDF)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.salida = Path(cls._tmp.name) / "campana"
        cls.rep = pipeline.campana_laboratorio(CASOS, cls.salida, compilar=False)
        cls.conn = sqlite3.connect(cls.salida / pipeline.NOMBRE_BASE)
        cls.conn.row_factory = sqlite3.Row

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls._tmp.cleanup()

    def fila_ficha(self, caso: str) -> sqlite3.Row:
        return self.conn.execute(
            "SELECT f.* FROM ficha_decision f WHERE f.inspeccion_id = ?", (ESP_CASOS[caso]["inspeccion_id"],)
        ).fetchone()

    def test_verificacion_y_resumen_del_reporte(self):
        v = self.rep["verificacion"]
        self.assertEqual(v["casos"]["coinciden"], len(ESP_CASOS), v["casos"]["detalle"])
        self.assertEqual(v["revisiones"]["coinciden"], len(REVISIONES), v["revisiones"]["detalle"])
        res = self.rep["resumen"]
        for clave in ("envios", "aceptados", "rechazados", "edificaciones", "por_categoria_evaluador", "por_categoria_final"):
            self.assertEqual(res[clave], ESP_CAMPANA[clave], clave)
        self.assertEqual(res["plataforma"]["por_categoria"], ESP_CAMPANA["vigentes_por_categoria"])
        self.assertEqual(res["plataforma"]["pendientes_revision"], len(ESP_CAMPANA["cola_al_corte"]))
        self.assertEqual(len(self.rep["revisiones"]["aplicadas"]), ESP_CAMPANA["revisiones"])
        self.assertEqual(self.rep["revisiones"]["errores"], [])
        self.assertEqual(self.rep["integridad"], {"huellas_distintas": 0, "claves_foraneas_rotas": 0, "integrity_check": "ok"})
        self.assertEqual(self.rep["reloj"]["corte"], ESPERADOS["corte"])

    def test_reporte_en_disco(self):
        datos = json.loads((self.salida / "reporte_laboratorio.json").read_text(encoding="utf-8"))
        self.assertEqual(datos["resumen"]["aceptados"], ESP_CAMPANA["aceptados"])
        md = (self.salida / "reporte_laboratorio.md").read_text(encoding="utf-8")
        self.assertIn(precare.AVISO_LABORATORIO, md)
        for seccion in ("## 3. Resultados por caso", "## 6. Revisión de segundo nivel", "## 8. Tiempos de operación",
                        "## 9. Almacenamiento", "## 13. Cuestiones operativas observadas"):
            self.assertIn(seccion, md)
        for caso in ESP_CASOS:
            self.assertIn(caso, md)
        self.assertIn(f"Casos: {len(ESP_CASOS)} de {len(ESP_CASOS)} coinciden", md)
        self.assertGreaterEqual(len(datos["cuestiones_operativas"]), 5)

    def test_tiempos_y_almacenamiento(self):
        for c in self.rep["casos"]:
            with self.subTest(caso=c["caso"]):
                self.assertGreater(c["tiempos_s"]["total"], 0.0)
                if c["aceptado"]:
                    for fase in ("captura", "replicas", "motor", "plataforma", "ficha", "informe", "aviso"):
                        self.assertIn(fase, c["tiempos_s"])
        self.assertEqual(self.rep["tiempos"]["fases"]["motor"]["n"], ESP_CAMPANA["aceptados"])
        a = self.rep["almacenamiento"]
        self.assertEqual(a["base_bytes"], (self.salida / pipeline.NOMBRE_BASE).stat().st_size)
        self.assertEqual(a["documentos"]["pdf"]["n"], 0)
        n_docs = 2 * ESP_CAMPANA["aceptados"] + len(ESP_CAMPANA["con_aviso"]) + 2 * ESP_CAMPANA["revisiones"]
        self.assertEqual(a["documentos"]["tex"]["n"], n_docs)
        self.assertEqual(a["registros_por_tabla"]["documento"], n_docs)
        self.assertEqual(a["registros_por_tabla"]["ficha_decision"], ESP_CAMPANA["aceptados"])
        self.assertEqual(a["registros_por_tabla"]["revision_segundo_nivel"], ESP_CAMPANA["revisiones"])

    def test_fichas_en_la_base(self):
        for caso, e in ACEPTADOS.items():
            with self.subTest(caso=caso):
                f = self.fila_ficha(caso)
                revisada = caso in REVISADOS
                self.assertEqual(f["categoria_evaluador"], e["categoria"])
                self.assertEqual(f["categoria"], categoria_final(caso))
                self.assertEqual(f["estado"], "emitida" if revisada or not e["requiere_segundo_nivel"] else "en_revision")
                prioridad = REVISADOS[caso]["esperado"]["prioridad_final"] if revisada else e["prioridad"]
                self.assertEqual(f["prioridad"], prioridad)
                self.assertEqual(bool(f["aviso_provisional"]), e["aviso_provisional"] and not revisada)
                self.assertEqual((f["version_tablas"], f["version_protocolo"]), ("v0-lab", precare.VERSION_PROTOCOLO))
                self.assertEqual(f["calculado_en"], e["calculado_en"])
                self.assertEqual(f["actividad_id"] is None, e["zona"] == "")
        claves = {e["clave_nivel"] for e in ACEPTADOS.values() if e["zona"]}
        self.assertEqual(self.conn.execute("SELECT count(*) FROM actividad_replicas").fetchone()[0], len(claves))
        self.assertEqual(self.conn.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_revisiones_en_la_base(self):
        for plan in REVISIONES:
            with self.subTest(caso=plan["caso"]):
                ficha = self.fila_ficha(plan["caso"])
                rev = self.conn.execute("SELECT * FROM revision_segundo_nivel WHERE ficha_id = ?", (ficha["id"],)).fetchone()
                esp = plan["esperado"]
                self.assertEqual(
                    (rev["revisor_id"], rev["categoria_revisor"], rev["categoria_final"], bool(rev["discrepancia"]), bool(rev["dentro_de_plazo"])),
                    (plan["revisor"]["id"], plan["categoria_revisor"], esp["categoria_final"], esp["discrepancia"], esp["dentro_de_plazo"]),
                )
                self.assertEqual(ficha["prioridad"], esp["prioridad_final"])

    def test_cola_de_revision_al_corte(self):
        obtenida = [(f["caso"], f["vencida"], f["horas_restantes"]) for f in self.rep["cola_revision"]]
        esperada = [(f["caso"], f["vencida"], f["horas_restantes"]) for f in ESP_CAMPANA["cola_al_corte"]]
        self.assertEqual(obtenida, esperada)
        con_aviso = {f["caso"]: f["aviso_provisional"] for f in self.rep["cola_revision"]}
        for caso, aviso in con_aviso.items():
            self.assertEqual(aviso, ESP_CASOS[caso]["aviso_provisional"])

    def test_reinspeccion_en_el_historial(self):
        r = ESP_CAMPANA["reinspeccion"]
        conn = plataforma.abrir(self.salida / pipeline.NOMBRE_BASE)
        try:
            hist = plataforma.historial(conn, r["edificacion_id"])
        finally:
            conn.close()
        self.assertEqual([h["categoria"] for h in hist], r["categorias"])
        self.assertEqual([h["fecha"] for h in hist], [ESP_CASOS[c]["fecha"] for c in r["casos"]])
        self.assertEqual([h["nivel_replicas"] for h in hist], [ESP_CASOS[c]["nivel_replicas"] for c in r["casos"]])
        self.assertEqual([h["categoria"] for h in self.rep["reinspecciones"][r["edificacion_id"]]], r["categorias"])

    def test_exportacion_csv(self):
        directorio = self.salida / "exportacion_csv"
        self.assertEqual({p.stem for p in directorio.glob("*.csv")}, set(plataforma.TABLAS))
        self.assertIn(precare.AVISO_LABORATORIO, (directorio / "LEEME.txt").read_text(encoding="utf-8"))
        with (directorio / "ficha_decision.csv").open(encoding="utf-8", newline="") as fh:
            filas = list(csv.DictReader(fh))
        self.assertEqual(len(filas), ESP_CAMPANA["aceptados"])
        por_inspeccion = {f["inspeccion_id"]: f for f in filas}
        for caso, e in ACEPTADOS.items():
            self.assertEqual(por_inspeccion[e["inspeccion_id"]]["categoria"], categoria_final(caso))
        with (directorio / "edificacion.csv").open(encoding="utf-8", newline="") as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), ESP_CAMPANA["edificaciones"])

    def test_geojson(self):
        geo = json.loads((self.salida / "edificaciones.geojson").read_text(encoding="utf-8"))
        self.assertEqual(geo["type"], "FeatureCollection")
        self.assertEqual(geo["aviso"], precare.AVISO_LABORATORIO)
        self.assertEqual(len(geo["features"]), ESP_CAMPANA["edificaciones"])
        ultimo: dict[str, str] = {}
        for caso, e in sorted(ACEPTADOS.items(), key=lambda kv: kv[1]["fecha"]):
            ultimo[e["edificacion_id"]] = caso
        for f in geo["features"]:
            caso = ultimo[f["id"]]
            with self.subTest(edificacion=f["id"]):
                lon, lat = envio_de(caso)["value"][0]["edificacion"]["ubicacion"]["coordinates"][:2]
                self.assertEqual(f["geometry"], {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]})
                self.assertEqual(f["properties"]["categoria"], categoria_final(caso))
                self.assertEqual(f["properties"]["inspeccion_id"], ESP_CASOS[caso]["inspeccion_id"])
        reinspeccionada = next(f for f in geo["features"] if f["id"] == ESP_CAMPANA["reinspeccion"]["edificacion_id"])
        self.assertEqual(reinspeccionada["properties"]["n_inspecciones"], 2)

    def test_tablero(self):
        html = (self.salida / "tablero.html").read_text(encoding="utf-8")
        self.assertIn(precare.AVISO_LABORATORIO, html)
        self.assertIn("<svg", html)
        self.assertIsNone(re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html))
        self.assertNotIn("<link", html)
        for e in ACEPTADOS.values():
            self.assertIn(e["edificacion_id"], html)

    def test_mapa_sin_marcas_superpuestas(self):
        """En la campaña, el anillo de Quibdó (6 edificaciones) tapaba un punto de Istmina."""
        from precare import tablero

        html = (self.salida / "tablero.html").read_text(encoding="utf-8")
        marcas = [(float(x), float(y)) for x, y in re.findall(r'<circle class="marca" cx="([\d.]+)" cy="([\d.]+)"', html)]
        self.assertEqual(len(marcas), ESP_CAMPANA["edificaciones"])
        minima = min(math.dist(p, q) for i, p in enumerate(marcas) for q in marcas[i + 1:])
        self.assertGreaterEqual(minima, 2 * tablero.RADIO_PUNTO - 0.2)  # coordenadas redondeadas a 0,1 px
        # Dos grupos vecinos: 6 puntos en (100, 100) y 3 en (100, 150). Repartidos cada uno en su anillo,
        # el punto de abajo del primero (y = 100 + 20,06) y el de arriba del segundo (y = 150 − 14,4) quedan
        # a 15,5 px; unidos, los 9 se reparten en un solo anillo alrededor de su centroide.
        posiciones = [(100.0, 100.0)] * 6 + [(100.0, 150.0)] * 3
        salida = tablero.separar_superpuestos(posiciones, radio=9.0)
        self.assertGreaterEqual(min(math.dist(p, q) for i, p in enumerate(salida) for q in salida[i + 1:]), 18.0)
        self.assertAlmostEqual(sum(p[1] for p in salida) / 9, (6 * 100.0 + 3 * 150.0) / 9, places=9)

    def test_documentos(self):
        docs = self.salida / "documentos"
        for caso, e in ACEPTADOS.items():
            with self.subTest(caso=caso):
                nombre = documentos.nombre_archivo_seguro(e["inspeccion_id"])
                ficha = (docs / caso / f"ficha_{nombre}.tex").read_text(encoding="utf-8")
                self.assertIn(documentos.escapar_latex(precare.AVISO_LABORATORIO), ficha)
                self.assertIn(f"Categoría {e['categoria']}:", ficha)
                self.assertTrue((docs / caso / f"informe_{nombre}.tex").is_file())
                self.assertEqual((docs / caso / f"aviso_{nombre}.tex").is_file(), e["aviso_provisional"])
                revisada = docs / caso / "revisada" / f"ficha_{nombre}.tex"
                self.assertEqual(revisada.is_file(), caso in REVISADOS)
                if caso in REVISADOS:
                    self.assertIn(f"Categoría {categoria_final(caso)}:", revisada.read_text(encoding="utf-8"))
        rutas = [f["ruta"] for f in self.conn.execute("SELECT ruta FROM documento")]
        self.assertTrue(all(r.startswith("documentos/") for r in rutas), rutas[:3])
        for ruta in rutas:
            self.assertTrue((self.salida / ruta).is_file(), ruta)

    def test_comparacion_con_fall_n(self):
        f = self.rep["fall_n"]
        if not DERIVADA.is_file():
            self.skipTest("no hay tabla derivada de fall_n")
        self.assertIn("eta_falln_thesis", f["tablas"])
        # Solo las tablas de los especímenes calibrados que existen; los retirados (sin δu admisible) no tienen tabla.
        derivadas = util.RAIZ_CARE / "tablas" / "derivadas"
        self.assertEqual(f["tablas"], [f"eta_falln_{c}" for c in calibracion.CALIBRADOS if (derivadas / f"eta_falln_{c}.csv").is_file()])
        self.assertEqual(f["retirados"], {c: calibracion.motivo_retiro(c) for c in calibracion.RETIRADOS})
        md = (self.salida / "reporte_laboratorio.md").read_text(encoding="utf-8")
        for clave in calibracion.RETIRADOS:
            self.assertNotIn(f"eta_falln_{clave}", f["tablas"])
            self.assertIn(f"- `{clave}`: {calibracion.motivo_retiro(clave)}", md)
        con_ductiles = [n for n, e in ACEPTADOS.items() if any(el["tipo"] == "columna_ductil" for el in envio_de(n)["value"][0]["elementos"])]
        self.assertEqual([c["caso"] for c in f["casos"]], con_ductiles)
        matriz = {"leve": "AAA", "ligero": "AAB", "moderado": "BBC", "severo": "CDD", "colapso": "DDD"}  # bajo, medio, alto
        for nombre in f["tablas"]:
            with (util.RAIZ_CARE / "tablas" / "derivadas" / f"{nombre}.csv").open(encoding="utf-8", newline="") as fh:
                fila = next(csv.DictReader(fh))
            eta_ductil = {c: float(fila[f"clase_{c}"]) for c in ("0", "I", "II", "III", "IV", "V")}
            for c in f["casos"]:
                with self.subTest(tabla=nombre, caso=c["caso"]):
                    self.assertEqual(c[nombre]["version"], f"v0-lab+{nombre}")
                    # R a mano: Σ η·Q / Σ Q por piso y dirección, con η de la tabla derivada para la columna dúctil.
                    grupos: dict[tuple[int, str], list[tuple[float, float]]] = {}
                    for el in envio_de(c["caso"])["value"][0]["elementos"]:
                        if el["tipo"] == "nudo":
                            continue
                        eta = eta_ductil[el["clase"]] if el["tipo"] == "columna_ductil" else TABLAS.eta[el["tipo"]][el["clase"]]
                        q = el["q"] if el["q"] is not None else TABLAS.peso_q[el["tipo"]]
                        grupos.setdefault((el["piso"], el["direccion"]), []).append((eta * q, q))
                    r_min = round(min(sum(a for a, _ in g) / sum(q for _, q in g) for g in grupos.values()), 12)
                    self.assertAlmostEqual(c[nombre]["r_min"], r_min, delta=1e-9)
                    banda = ("colapso" if r_min <= 0 else "leve" if r_min >= 0.95 else "ligero" if r_min >= 0.80
                             else "moderado" if r_min >= 0.60 else "severo")
                    self.assertEqual(c[nombre]["banda"], banda)
                    e = ESP_CASOS[c["caso"]]
                    uso = envio_de(c["caso"])["value"][0]["edificacion"]["uso"]
                    if e["categoria_prevalentes"] is None and e["categoria_no_estructural"] is None:
                        cat = matriz[banda]["bajo medio alto".split().index(e["nivel_replicas"])]
                        if uso in ("educativa", "salud") and e["nivel_replicas"] == "alto":
                            cat = "ABCDD"["ABCD".index(cat) + 1]
                        self.assertEqual(c[nombre]["categoria"], cat)
        # Edificaciones sintéticas: con todas las columnas en clase V, R = 0 (η_V = 0) y D con cualquier tabla.
        sinteticos = {s["clase"]: s for s in f["sinteticos"]}
        for nombre in ["v0-lab"] + f["tablas"]:
            v = sinteticos["V"][nombre]
            self.assertEqual((v["r_min"], v["banda"], v["categorias"]), (0.0, "colapso", {"bajo": "D", "medio": "D", "alto": "D"}))
        # Clase III con v0-lab: η = 0,50, severo: C, D y D.
        self.assertEqual(sinteticos["III"]["v0-lab"]["categorias"], {"bajo": "C", "medio": "D", "alto": "D"})

    def test_firma_y_causa_tras_la_revision(self):
        f19 = self.fila_ficha("caso_19_sin_matricula")
        self.assertEqual((f19["firma_nombre"], f19["firma_rol"], f19["firma_matricula"]),
                         ("Ingeniera revisora de laboratorio 03 (ficticia)", "ingeniero", "LAB-0103"))
        nombre = documentos.nombre_archivo_seguro(ESP_CASOS["caso_19_sin_matricula"]["inspeccion_id"])
        revisada = self.salida / "documentos" / "caso_19_sin_matricula" / "revisada"
        ficha = (revisada / f"ficha_{nombre}.tex").read_text(encoding="utf-8")
        informe = (revisada / f"informe_{nombre}.tex").read_text(encoding="utf-8")
        self.assertIn("Matrícula profesional: LAB-0103", ficha)
        self.assertNotIn("no puede firmarse", ficha)
        self.assertIn("LAB-0103", informe)
        self.assertNotIn("matrícula profesional no registrada", informe)
        for caso in ("caso_09_inclinacion_r_alto", "caso_11_relleno_sin_foto", "caso_21_clase_v_aislada"):
            self.assertEqual(self.fila_ficha(caso)["causa"], "revision_segundo_nivel", caso)
        self.assertEqual(self.fila_ficha("caso_08_gas")["causa"], "no_estructural")  # el revisor no subió la categoría

    def test_nota_del_rechazo_segun_su_fase(self):
        notas = " ".join(self.rep["cuestiones_operativas"])
        self.assertIn("El envío caso_16_envio_invalido.json se rechazó en la captura", notas)
        (rechazado,) = [c for c in self.rep["casos"] if not c["aceptado"]]
        self.assertEqual(rechazado["fase_rechazo"], "captura")


@unittest.skipUnless(DERIVADA.is_file(), "no hay tabla eta derivada de fall_n en care/tablas/derivadas")
class PruebaTablaDerivadaDeFallN(unittest.TestCase):
    """La tabla eta derivada con el motor fall_n se usa en una corrida y queda en la versión de la ficha."""

    def test_corrida_con_la_tabla_derivada(self):
        with DERIVADA.open(encoding="utf-8", newline="") as fh:
            fila = next(f for f in csv.DictReader(fh) if f["tipo"] == "columna_ductil")
        eta = {c: float(fila[f"clase_{c}"]) for c in ("0", "I", "II", "III", "IV", "V")}
        tablas = cargar_tablas(eta_alterna=DERIVADA)
        self.assertEqual(tablas.version, "v0-lab+eta_falln_thesis")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            conn = plataforma.abrir(Path(tmp) / "base.sqlite")
            try:
                r = pipeline.procesar_envio(
                    CASOS / "caso_01_a_por_r.json", tablas, None, conn, Path(tmp) / "docs", compilar=False,
                    ahora=ESP_CASOS["caso_01_a_por_r"]["calculado_en"], zonas=ZONAS,
                )
                self.assertTrue(r["aceptado"], r["errores"])
                res = r["resultado"]
                # caso_01 con la tabla derivada (todas las columnas son dúctiles con Q = 1):
                # piso 1 X: clases 0, I, I, II; piso 1 Y: 0, 0, I, II; piso 2 X: 0, 0, 0, I; piso 2 Y: 0, 0, 0, 0.
                esperado = {
                    (1, "X"): (eta["0"] + 2 * eta["I"] + eta["II"]) / 4,
                    (1, "Y"): (2 * eta["0"] + eta["I"] + eta["II"]) / 4,
                    (2, "X"): (3 * eta["0"] + eta["I"]) / 4,
                    (2, "Y"): eta["0"],
                }
                for p in res.r_por_piso:
                    self.assertAlmostEqual(p.r, esperado[(p.piso, p.direccion)], delta=1e-9)
                self.assertAlmostEqual(res.r_min, min(esperado.values()), delta=1e-9)
                self.assertEqual(res.version_tablas, "v0-lab+eta_falln_thesis")
                # tabla_propia = no con factores distintos de los frágiles: advertencia y revisión de segundo nivel.
                (alerta,) = [a for a in res.alertas if a.codigo == "tabla_eta_derivada"]
                self.assertIn("no es necesariamente conservadora", alerta.mensaje)
                self.assertNotIn("tipologia_sin_tabla_propia", [a.codigo for a in res.alertas])
                self.assertEqual(res.estado, "en_revision")
                ficha = plataforma.obtener_ficha(conn, r["ids"]["ficha_id"])
                self.assertEqual(ficha["version_tablas"], "v0-lab+eta_falln_thesis")
                version = conn.execute("SELECT version, factores FROM version_calibracion WHERE id = ?", (ficha["version_id"],)).fetchone()
                self.assertEqual(version["version"], "v0-lab+eta_falln_thesis")
                self.assertEqual(json.loads(version["factores"])["eta"]["columna_ductil"], eta)
                tex = Path(r["documentos"]["ficha"]["tex"]).read_text(encoding="utf-8")
                self.assertIn(documentos.escapar_latex("v0-lab+eta_falln_thesis"), tex)
            finally:
                conn.close()
        self.assertEqual(pipeline.tablas_de_version("v0-lab+eta_falln_thesis").eta["columna_ductil"], eta)


class PruebaCLI(unittest.TestCase):
    """``python -m precare`` con subprocess."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_ayuda_con_todas_las_ordenes(self):
        p = correr_cli("--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        for orden in ("formulario", "replicas", "procesar", "revisar", "tablero", "calibrar", "laboratorio"):
            self.assertIn(orden, p.stdout)
        self.assertIn("uso:", p.stdout)
        p = correr_cli("calibrar", "--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--sin-correr", p.stdout)
        self.assertEqual(correr_cli().returncode, 2)

    def test_replicas(self):
        p = correr_cli("replicas", "--fecha", "2026-10-21", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        datos = json.loads(p.stdout)
        niveles = {z["zona_id"]: z["nivel"] for z in datos["zonas"]}
        self.assertEqual(niveles["pacifico_centro"], ESPERADOS["niveles_replicas"]["pacifico_centro@2026-10-21"]["nivel"])
        self.assertEqual(niveles["narino_costa"], ESPERADOS["niveles_replicas"]["narino_costa@2026-10-21"]["nivel"])
        self.assertEqual(niveles["enjambre_choco"], "alto")
        p = correr_cli("replicas", "--fecha", "2026-08-01")
        self.assertEqual(p.returncode, 1)
        self.assertIn("anterior al sismo principal", p.stderr)

    def test_procesar_revisar_y_tablero(self):
        base = self.dir / "base.sqlite"
        caso = CASOS / "caso_03_c_por_r.json"
        p = correr_cli("procesar", str(caso), "--base", str(base), "--docs", str(self.dir / "docs"), "--sin-pdf", "--reloj-envio")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("categoría C", p.stdout)
        self.assertIn(precare.AVISO_LABORATORIO, p.stdout)
        p = correr_cli(
            "revisar", str(caso), "--base", str(base), "--revisor-id", "REV-CLI-01", "--revisor-nombre", "Revisora de la prueba (ficticia)",
            "--matricula", "LAB-0901", "--categoria", "D", "--concepto", "Concepto de la prueba de la línea de órdenes.",
            "--fecha", "2026-10-21T12:00:00-05:00", "--docs", str(self.dir / "revisada"), "--sin-pdf",
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("final D", p.stdout)
        conn = sqlite3.connect(base)
        try:
            categoria, estado, prioridad, calculado = conn.execute(
                "SELECT categoria, estado, prioridad, calculado_en FROM ficha_decision"
            ).fetchone()
            self.assertEqual((categoria, estado, prioridad), ("D", "emitida", "alta"))
            self.assertEqual(calculado, ESP_CASOS["caso_03_c_por_r"]["calculado_en"])  # --reloj-envio
            self.assertEqual(conn.execute("SELECT count(*) FROM revision_segundo_nivel").fetchone()[0], 1)
        finally:
            conn.close()
        self.assertTrue(any((self.dir / "revisada").glob("ficha_*.tex")))
        p = correr_cli("revisar", str(caso), "--base", str(base), "--revisor-id", "REV-CLI-01", "--revisor-nombre", "Otra",
                       "--matricula", "LAB-0901", "--categoria", "D", "--concepto", "Segunda revisión")
        self.assertEqual(p.returncode, 1)  # la ficha ya tiene revisión
        p = correr_cli("tablero", "--base", str(base), "--salida", str(self.dir / "tablero.html"), "--ahora", ESPERADOS["corte"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(precare.AVISO_LABORATORIO, (self.dir / "tablero.html").read_text(encoding="utf-8"))

    def test_procesar_envio_invalido(self):
        p = correr_cli("procesar", str(CASOS / "caso_16_envio_invalido.json"), "--base", str(self.dir / "base.sqlite"))
        self.assertEqual(p.returncode, 1)
        self.assertIn("RECHAZADO", p.stdout)
        self.assertIn("'VI' no es una opción válida", p.stdout)

    def test_laboratorio_sin_pdf(self):
        salida = self.dir / "campana"
        p = correr_cli("laboratorio", "--casos", str(CASOS), "--salida", str(salida), "--sin-pdf")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn(f"casos {len(ESP_CASOS)}/{len(ESP_CASOS)}", p.stdout)
        for nombre in ("reporte_laboratorio.md", "reporte_laboratorio.json", "tablero.html", "edificaciones.geojson", pipeline.NOMBRE_BASE):
            self.assertTrue((salida / nombre).is_file(), nombre)

    @unittest.skipUnless(HAY_OPENPYXL, "openpyxl no está instalado")
    def test_formulario(self):
        p = correr_cli("formulario", "--directorio", str(self.dir))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((self.dir / f"{formulario.FORM_ID}.xlsx").is_file())


class PruebaCoherenciaEntreModulos(unittest.TestCase):
    """Acuerdos entre módulos que la integración necesita."""

    def test_prioridad_tras_la_revision_con_el_uso_real(self):
        for uso, esperada in (("vivienda", "baja"), ("educativa", "media")):
            with self.subTest(uso=uso):
                edif = util.edificacion(uso=uso)
                elementos = util.elementos_uniformes("0") + [util.Elemento("N1", 1, "X", "nudo", "IV", fotos=["n.jpg"])]
                res = decision.evaluar(util.inspeccion(elementos=elementos, edificacion=edif), TABLAS, {"pacifico_centro": "bajo"},
                                       ahora="2026-10-21T08:00:00-05:00")
                self.assertEqual((res.categoria, res.prioridad, res.estado), ("A", "baja", "en_revision"))
                revisor = Evaluador("REV-T", "Revisor de prueba", "revisor", "LAB-0999")
                nuevo, _ = revision.aplicar_concepto(res, revisor, "B", "Concepto", "2026-10-21T10:00:00-05:00", TABLAS, edificacion=edif)
                self.assertEqual(nuevo.prioridad, esperada)
                self.assertEqual(nuevo.prioridad, decision.prioridad("B", edif, TABLAS))
        with self.assertRaises(ValueError):
            revision.aplicar_concepto(res, revisor, "B", "Concepto", "2026-10-21T10:00:00-05:00", TABLAS,
                                      edificacion=util.edificacion(id="OTRA"))

    def test_prioridad_revisada_igual_en_el_motor_y_en_la_plataforma(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            conn = plataforma.abrir(Path(tmp) / "base.sqlite")
            try:
                plan = REVISADOS["caso_11_relleno_sin_foto"]  # A en vivienda → el revisor propone B
                r = pipeline.procesar_envio(CASOS / "caso_11_relleno_sin_foto.json", TABLAS, None, conn, None,
                                            ahora=ESP_CASOS["caso_11_relleno_sin_foto"]["calculado_en"], zonas=ZONAS)
                rev = pipeline.aplicar_revision(conn, r["ids"]["ficha_id"], r["inspeccion"], r["resultado"], Evaluador(**plan["revisor"]),
                                                plan["categoria_revisor"], plan["concepto"], plan["fecha"], TABLAS)
                ficha = plataforma.obtener_ficha(conn, r["ids"]["ficha_id"])
            finally:
                conn.close()
        self.assertEqual(rev["resultado"].prioridad, plan["esperado"]["prioridad_final"])
        self.assertEqual(ficha["prioridad"], rev["resultado"].prioridad)

    def test_vocabularios_compartidos(self):
        # Las causas del motor más la de la revisión de segundo nivel.
        self.assertEqual(set(decision.ORDEN_CAUSA) | {revision.CAUSA_REVISION}, set(plataforma.CAUSAS))
        self.assertEqual(set(decision.ORDEN_CAUSA) | {revision.CAUSA_REVISION}, set(documentos.CAUSAS))
        self.assertEqual(plataforma.CAUSA_REVISION, revision.CAUSA_REVISION)
        self.assertEqual(set(revision.ROLES_REVISOR), set(plataforma.ROLES_REVISOR))
        self.assertEqual(tuple(plataforma.TIPOS_DOCUMENTO), documentos.TIPOS_DOCUMENTO)
        self.assertEqual(pipeline.TIPOS_DOCUMENTO, documentos.TIPOS_DOCUMENTO)
        self.assertLessEqual(set(coherencia.CODIGOS_ALERTA.values()), set(SEVERIDADES_ALERTA))
        self.assertEqual(set(formulario.ZONAS), set(ZONAS))
        for codigo, m in formulario.MUNICIPIOS.items():
            self.assertEqual(m.zona or None, replicas.zona_de_municipio(ZONAS, codigo), codigo)

    def test_resultado_ida_y_vuelta_por_diccionario(self):
        insp, res = evaluar_caso("caso_10_fuera_plano_confinada")
        self.assertEqual(pipeline.resultado_desde_dict(res.a_dict()), res)
        self.assertEqual(pipeline.resultado_desde_dict(json.loads(json.dumps(res.a_dict()))), res)

    def test_tablas_de_version(self):
        self.assertEqual(pipeline.tablas_de_version("v0-lab").version, "v0-lab")
        with self.assertRaises(ErrorTablas):
            pipeline.tablas_de_version("v0-lab+eta_que_no_existe")

    def test_instante_del_envio(self):
        envio = {"__id": "uuid:x", "__system": {"submissionDate": "2026-10-21T15:28:52.414Z"}}
        self.assertEqual(pipeline.instante_envio(envio), "2026-10-21T10:28:52-05:00")
        self.assertEqual(pipeline.instante_envio({"value": [envio]}), "2026-10-21T10:28:52-05:00")
        self.assertIsNone(pipeline.instante_envio({"__id": "uuid:x"}))
        self.assertIsNone(pipeline.instante_envio({"value": [envio, envio]}))
        for caso, e in ACEPTADOS.items():
            self.assertEqual(pipeline.instante_envio(envio_de(caso)), e["calculado_en"], caso)


@unittest.skipUnless(HAY_XELATEX, "requiere xelatex")
class PruebaCompilacionDeUnCaso(unittest.TestCase):
    """Un caso de punta a punta con compilación real de la ficha, el informe y el aviso."""

    def test_caso_con_aviso_compilado(self):
        caso = "caso_07_caida_no_aislable"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            conn = plataforma.abrir(Path(tmp) / "base.sqlite")
            try:
                r = pipeline.procesar_envio(CASOS / f"{caso}.json", TABLAS, None, conn, Path(tmp) / "docs", compilar=True,
                                            ahora=ESP_CASOS[caso]["calculado_en"], zonas=ZONAS, raiz_rutas=Path(tmp))
                filas = conn.execute("SELECT tipo, formato, ruta, sha256 FROM documento ORDER BY tipo").fetchall()
            finally:
                conn.close()
            self.assertEqual([f["tipo"] for f in filas], ["aviso", "ficha", "informe"])
            for f in filas:
                with self.subTest(tipo=f["tipo"]):
                    ruta = Path(tmp) / f["ruta"]
                    self.assertEqual(f["formato"], "pdf")
                    self.assertEqual(ruta.read_bytes()[:5], b"%PDF-")
                    self.assertEqual(hashlib.sha256(ruta.read_bytes()).hexdigest(), f["sha256"])
            if not HAY_PDFTOTEXT:
                return
            aviso = normalizar(precare.AVISO_LABORATORIO)
            textos = {t: documentos.extraer_texto_pdf(r["documentos"][t]["pdf"]) for t in ("ficha", "informe", "aviso")}
            for tipo, texto in textos.items():
                paginas = [p for p in texto.split("\f") if p.strip()]
                for n, pagina in enumerate(paginas, start=1):
                    with self.subTest(tipo=tipo, pagina=n):
                        self.assertIn(aviso, normalizar(pagina))
            self.assertIn("NO OCUPAR", normalizar(textos["aviso"]))
            self.assertIn("Categoría C", normalizar(textos["ficha"]))
            self.assertIn(len([p for p in textos["informe"].split("\f") if p.strip()]), (1, 2))

    def test_ruta_mas_larga_que_max_path(self):
        """En la campaña, XeLaTeX falló con rutas de 258 caracteres o más (MAX_PATH de Windows)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            profundo = Path(tmp)
            while len(str(profundo.resolve())) < 230:
                profundo = profundo / "directorio_de_prueba_con_un_nombre_largo"
            insp, res = evaluar_caso("caso_01_a_por_r")
            try:
                profundo.mkdir(parents=True)
                doc = documentos.generar_ficha(insp, res, TABLAS, profundo, compilar=True)
            except OSError:
                self.skipTest("el sistema no permite crear rutas de más de 260 caracteres")
            self.assertGreater(len(str(Path(doc["tex"]).resolve())), 260)
            self.assertIsNotNone(doc["pdf"])
            self.assertEqual(Path(doc["pdf"]).read_bytes()[:5], b"%PDF-")
            self.assertEqual(sorted(p.suffix for p in profundo.iterdir()), [".pdf", ".tex"])



def copia_de_tablas(destino: Path, version: str, *, zona_manual: str | None = None, nivel_manual: str = "bajo") -> Path:
    """Copia de tablas/v0-lab con otra versión y, si se pide, una zona en modo manual."""
    shutil.copytree(util.RAIZ_CARE / "tablas" / "v0-lab", destino)
    manifest = json.loads((destino / "manifest.json").read_text(encoding="utf-8"))
    manifest["version"] = version
    (destino / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if zona_manual:
        with (destino / "zonas_replicas.csv").open(encoding="utf-8", newline="") as fh:
            filas = list(csv.DictReader(fh))
        for f in filas:
            if f["zona_id"] == zona_manual:
                f.update(modo="manual", nivel_manual=nivel_manual, a="", b="", p="", c="", m_referencia="")
        with (destino / "zonas_replicas.csv").open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)
    return destino


class PruebaCorreccionesDeLaIntegracion(unittest.TestCase):
    """Comportamientos corregidos tras la revisión adversarial (sin compilar PDF)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.conn = plataforma.abrir(self.dir / "base.sqlite")
        self.addCleanup(self.conn.close)

    def procesar(self, origen, ahora="2026-10-21T10:00:00-05:00", **kw):
        kw.setdefault("zonas", ZONAS)
        return pipeline.procesar_envio(origen, kw.pop("tablas", TABLAS), kw.pop("niveles", None), self.conn,
                                       kw.pop("docs", None), compilar=False, ahora=ahora, **kw)

    def test_reprocesar_tras_la_revision_no_rehace_documentos(self):
        caso = CASOS / "caso_07_caida_no_aislable.json"
        r = self.procesar(caso, docs=self.dir / "d1")
        self.assertEqual((r["resultado"].categoria, r["existente"]), ("C", False))
        revisor = Evaluador("REV-T", "Revisor de prueba", "revisor", "LAB-0999")
        pipeline.aplicar_revision(self.conn, r["ids"]["ficha_id"], r["inspeccion"], r["resultado"], revisor, "D",
                                  "Daño en columnas no registrado", "2026-10-21T12:00:00-05:00", TABLAS)
        n_docs = self.conn.execute("SELECT count(*) FROM documento").fetchone()[0]
        otra = self.procesar(caso, ahora="2026-10-22T09:00:00-05:00", docs=self.dir / "d2")
        self.assertTrue(otra["aceptado"])
        self.assertTrue(otra["existente"])
        self.assertEqual({k: otra["vigente"][k] for k in ("categoria", "estado", "causa")},
                         {"categoria": "D", "estado": "emitida", "causa": "revision_segundo_nivel"})
        self.assertIsNotNone(otra["vigente"]["revision_id"])
        self.assertEqual(otra["documentos"], {})
        self.assertFalse((self.dir / "d2").exists())
        self.assertEqual(self.conn.execute("SELECT count(*) FROM documento").fetchone()[0], n_docs)
        self.assertEqual(self.conn.execute("SELECT calculado_en FROM ficha_decision").fetchone()[0], "2026-10-21T10:00:00-05:00")

    def test_envio_que_no_esta_en_utf8(self):
        ruta = self.dir / "caso_08_cp1252.json"
        ruta.write_bytes((CASOS / "caso_08_gas.json").read_text(encoding="utf-8").encode("cp1252"))
        r = self.procesar(ruta)
        self.assertFalse(r["aceptado"])
        self.assertEqual(r["fase_rechazo"], "captura")
        self.assertIn("no está en UTF-8", r["errores"][0])

    def test_zona_de_otro_evento_posterior_no_rechaza(self):
        zonas = dict(ZONAS)
        otra = copy.deepcopy(ZONAS["narino_costa"])
        otra.zona_id, otra.evento_id, otra.fecha_principal, otra.municipios_divipola = "otra_zona", "SGC-20261001", "2026-10-01", ()
        zonas["otra_zona"] = otra
        datos = envio_de("caso_01_a_por_r")
        datos["value"][0]["evento"]["fecha_inspeccion"] = "2026-09-15"
        datos["value"][0]["__system"]["submissionDate"] = "2026-09-15T15:00:00.000Z"
        r = self.procesar(datos, zonas=zonas)
        self.assertTrue(r["aceptado"], r["errores"])
        self.assertEqual(set(r["niveles"]), {"pacifico_centro"})  # solo la zona de la inspección
        # Con el evento de otra zona se rechaza: el nivel y la actividad deben ser del mismo evento.
        datos = envio_de("caso_01_a_por_r")
        datos["value"][0]["evento"]["evento_id"] = "SGC-20261001"
        r = self.procesar(datos, zonas=zonas)
        self.assertFalse(r["aceptado"])
        self.assertIn("es del evento SGC-20260810", r["errores"][0])

    def test_zonas_de_la_version_de_las_tablas(self):
        tablas = cargar_tablas(copia_de_tablas(self.dir / "v9-lab", "v9-lab", zona_manual="pacifico_centro"))
        r = pipeline.procesar_envio(CASOS / "caso_01_a_por_r.json", tablas, None, self.conn, None, compilar=False,
                                    ahora="2026-10-21T10:00:00-05:00")
        self.assertTrue(r["aceptado"], r["errores"])
        self.assertEqual((r["resultado"].nivel_replicas, r["nivel"]["fuente"]), ("bajo", "manual"))
        actividad = self.conn.execute("SELECT zona_id, nivel, version_tablas, fuente FROM actividad_replicas").fetchone()
        self.assertEqual(tuple(actividad), ("pacifico_centro", "bajo", "v9-lab", "manual"))

    def test_nivel_del_equipo_y_nivel_calculado_el_mismo_dia(self):
        a = self.procesar(CASOS / "caso_01_a_por_r.json")
        datos = envio_de("caso_01_a_por_r")
        datos["value"][0]["__id"] = datos["value"][0]["meta"]["instanceID"] = "uuid:00000000-0000-4000-8000-000000000002"
        datos["value"][0]["edificacion"]["edificacion_id"] = "EDI-OTRA-0002"
        b = self.procesar(datos, niveles={"pacifico_centro": "alto"})
        self.assertTrue(a["aceptado"] and b["aceptado"], b["errores"])
        fuentes = sorted(tuple(f) for f in self.conn.execute("SELECT fuente, nivel FROM actividad_replicas"))
        self.assertEqual(fuentes, [("equipo", "alto"), ("rj", "medio")])

    def test_campana_no_borra_una_carpeta_ajena(self):
        salida = self.dir / "proyecto"
        (salida / "documentos" / "contratos").mkdir(parents=True)
        (salida / "documentos" / "contratos" / "acta.txt").write_text("dato del usuario", encoding="utf-8")
        casos = self.dir / "casos"
        casos.mkdir()
        shutil.copyfile(CASOS / "caso_01_a_por_r.json", casos / "caso_01_a_por_r.json")
        with self.assertRaises(pipeline.ErrorSalida):
            pipeline.campana_laboratorio(casos, salida, compilar=False)
        self.assertTrue((salida / "documentos" / "contratos" / "acta.txt").is_file())
        # La salida de una campaña anterior sí se reescribe.
        otra = self.dir / "campana"
        pipeline.campana_laboratorio(casos, otra, compilar=False)
        self.assertTrue((otra / pipeline.MARCADOR_CAMPANA).is_file())
        pipeline.campana_laboratorio(casos, otra, compilar=False)
        self.assertTrue((otra / "reporte_laboratorio.json").is_file())


class PruebaVerificacionDeLaCampana(unittest.TestCase):
    """La verificación contra esperados.json detecta las diferencias (prueba negativa)."""

    def test_detecta_diferencias_y_claves_desconocidas(self):
        esperados = copy.deepcopy(ESPERADOS)
        esperados["casos"]["caso_01_a_por_r"]["categoria"] = "B"
        esperados["casos"]["caso_01_a_por_r"]["r_min"] = 0.5
        esperados["casos"]["caso_02_b_por_r"]["clave_inventada"] = 1
        esperados["casos"]["caso_03_c_por_r"]["r_por_piso"][0]["n_elementos"] = 99
        esperados["revisiones"][0]["esperado"]["causa_final"] = "prevalente"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ruta = Path(tmp) / "esperados_alterados.json"
            ruta.write_text(json.dumps(esperados, ensure_ascii=False), encoding="utf-8")
            rep = pipeline.campana_laboratorio(CASOS, Path(tmp) / "salida", compilar=False, esperados=ruta)
        v = rep["verificacion"]
        self.assertEqual(v["casos"]["coinciden"], v["casos"]["total"] - 3)
        detalle = {d["caso"]: " ".join(d["diferencias"]) for d in v["casos"]["detalle"]}
        self.assertIn("categoria: se esperaba 'B' y se obtuvo 'A'", detalle["caso_01_a_por_r"])
        self.assertIn("r_min: se esperaba 0.5", detalle["caso_01_a_por_r"])
        self.assertIn("clave desconocida en esperados.json: 'clave_inventada'", detalle["caso_02_b_por_r"])
        self.assertIn("n_elementos: se esperaba 99", detalle["caso_03_c_por_r"])
        self.assertEqual(v["revisiones"]["coinciden"], v["revisiones"]["total"] - 1)

    def test_la_orden_laboratorio_sale_con_1_si_no_coincide(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            casos = Path(tmp) / "casos"
            shutil.copytree(CASOS, casos)
            esperados = json.loads((casos / "esperados.json").read_text(encoding="utf-8"))
            esperados["casos"]["caso_01_a_por_r"]["prioridad"] = "alta"
            (casos / "esperados.json").write_text(json.dumps(esperados, ensure_ascii=False), encoding="utf-8")
            p = correr_cli("laboratorio", "--casos", str(casos), "--salida", str(Path(tmp) / "salida"), "--sin-pdf")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn(f"casos {len(ESP_CASOS) - 1}/{len(ESP_CASOS)}", p.stdout)


class PruebaOpcionesDeLaCLI(unittest.TestCase):
    """Opciones de la línea de órdenes que no cubrían las demás pruebas."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    @unittest.skipUnless(DERIVADA.is_file(), "no hay tabla eta derivada de fall_n")
    def test_procesar_con_eta_alterna_nivel_ahora_y_json(self):
        p = correr_cli("procesar", str(CASOS / "caso_01_a_por_r.json"), "--base", str(self.dir / "b.sqlite"), "--json",
                       "--eta-alterna", str(DERIVADA), "--nivel", "pacifico_centro=alto", "--ahora", "2026-10-21T09:00:00-05:00")
        self.assertEqual(p.returncode, 0, p.stderr)
        (envio,) = json.loads(p.stdout)["envios"]
        res = envio["resultado"]
        self.assertEqual((res["version_tablas"], res["nivel_replicas"], res["calculado_en"]),
                         ("v0-lab+eta_falln_thesis", "alto", "2026-10-21T09:00:00-05:00"))
        # Piso 1 X con la tabla de thesis: (1 + 2·0,998 + 0,826)/4 = 0,9555 (leve): con nivel alto, A.
        self.assertAlmostEqual(res["r_min"], 0.9555, places=9)
        self.assertEqual(res["categoria"], "A")
        self.assertEqual(res["estado"], "en_revision")  # tabla_eta_derivada
        self.assertEqual(correr_cli("procesar", str(CASOS / "caso_01_a_por_r.json"), "--base", str(self.dir / "c.sqlite"),
                                    "--nivel", "pacifico_centro=extremo").returncode, 2)

    def test_procesar_con_tablas_de_otro_directorio_y_varios_envios(self):
        tablas = copia_de_tablas(self.dir / "v9-lab", "v9-lab", zona_manual="pacifico_centro", nivel_manual="alto")
        respuesta = envio_de("caso_01_a_por_r")
        respuesta["value"].append(envio_de("caso_02_b_por_r")["value"][0])
        ruta = self.dir / "submissions.json"
        ruta.write_text(json.dumps(respuesta, ensure_ascii=False), encoding="utf-8")
        p = correr_cli("procesar", str(ruta), "--base", str(self.dir / "b.sqlite"), "--tablas", str(tablas), "--reloj-envio")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("submissions.json#1: categoría B", p.stdout)  # 0,9125 ligero con nivel alto (manual de v9-lab)
        self.assertIn("submissions.json#2:", p.stdout)
        conn = sqlite3.connect(self.dir / "b.sqlite")
        try:
            versiones = {f[0] for f in conn.execute("SELECT version_tablas FROM ficha_decision")}
            calculados = sorted(f[0] for f in conn.execute("SELECT calculado_en FROM ficha_decision"))
        finally:
            conn.close()
        self.assertEqual(versiones, {"v9-lab"})
        self.assertEqual(calculados, sorted([ESP_CASOS["caso_01_a_por_r"]["calculado_en"], ESP_CASOS["caso_02_b_por_r"]["calculado_en"]]))
        p = correr_cli("procesar", str(ruta), "--base", str(self.dir / "b.sqlite"), "--tablas", str(tablas))
        self.assertIn("ya estaba registrado", p.stdout)

    def test_revisar_con_rol_entidad_y_tabla_externa(self):
        externa = self.dir / "eta_lab_x.csv"
        if not DERIVADA.is_file():
            self.skipTest("no hay tabla eta derivada de fall_n")
        shutil.copyfile(DERIVADA, externa)
        caso = CASOS / "caso_03_c_por_r.json"
        base = self.dir / "b.sqlite"
        p = correr_cli("procesar", str(caso), "--base", str(base), "--eta-alterna", str(externa), "--ahora", "2026-10-21T10:00:00-05:00")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        externa.unlink()  # la tabla ya no está en su archivo: la revisión usa la versión registrada
        p = correr_cli("revisar", str(caso), "--base", str(base), "--revisor-id", "REV-ING-1", "--revisor-nombre", "Ingeniera de prueba",
                       "--rol", "ingeniero", "--entidad", "Entidad de prueba", "--matricula", "LAB-0901", "--categoria", "C",
                       "--concepto", "Conforme.", "--fecha", "2026-10-21")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("dentro del plazo: sí", p.stdout)
        conn = sqlite3.connect(base)
        try:
            self.assertEqual(conn.execute("SELECT rol, entidad FROM evaluador WHERE id = 'REV-ING-1'").fetchone(), ("ingeniero", "Entidad de prueba"))
        finally:
            conn.close()

    def test_replicas_con_otra_tabla_de_zonas_y_version(self):
        tablas = copia_de_tablas(self.dir / "v9-lab", "v9-lab", zona_manual="pacifico_centro")
        p = correr_cli("replicas", "--zonas", str(tablas / "zonas_replicas.csv"), "--fecha", "2026-10-21", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        niveles = {z["zona_id"]: z["nivel"] for z in json.loads(p.stdout)["zonas"]}
        self.assertEqual(niveles["pacifico_centro"], "bajo")
        p = correr_cli("--version")
        self.assertEqual(p.returncode, 0)
        self.assertIn(f"pre-CaRe {precare.__version__} (protocolo {precare.VERSION_PROTOCOLO})", p.stdout)


if __name__ == "__main__":
    unittest.main()
