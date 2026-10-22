# SPDX-License-Identifier: GPL-3.0-or-later
"""Integración de extremo a extremo del prototipo de laboratorio pre-CaRe v0-lab.

Encadena, en un entorno controlado, los componentes básicos de CaRe:

1. captura: envío del formulario (JSON de la API OData de ODK Central) →
   ``modelo.Inspeccion`` (``captura``);
2. réplicas: nivel de la zona en la fecha de la inspección (``replicas``:
   Reasenberg y Jones, o nivel manual para el enjambre del Chocó);
3. motor: R por piso y dirección, regla de decisión, coherencia y revisión de
   segundo nivel (``decision``, ``coherencia``, ``revision``);
4. plataforma: evento, actividad de réplicas, versión de tablas, inspección y
   ficha en SQLite (``plataforma``);
5. documentos: ficha técnica, informe para los ocupantes y aviso provisional
   en PDF (``documentos``);
6. revisión de segundo nivel, exportaciones CSV y GeoJSON y tablero territorial
   (``tablero``).

:func:`procesar_envio` hace los pasos 1 a 5 con un envío. :func:`aplicar_revision`
aplica el concepto de un revisor, lo registra y regenera la ficha y el informe.
:func:`campana_laboratorio` corre la campaña con los casos controlados de
``care/casos/laboratorio``: aplica las revisiones definidas en ``esperados.json``,
exporta, genera el tablero, mide los tiempos de cada fase y escribe
``reporte_laboratorio.json`` y ``reporte_laboratorio.md``.

Reloj de la campaña: para que la campaña sea reproducible, cada ficha se calcula
con el instante en que ODK Central recibió el envío (``__system.submissionDate``,
en hora de Colombia) y las revisiones llevan su propio instante; la cola de
revisión y el tablero se evalúan en el instante de corte de ``esperados.json``.
Los tiempos de operación del reporte son de reloj real.

Es un prototipo de laboratorio (TRL 4): las tablas no están calibradas para
Colombia y nada de lo que produce sirve para decisiones de ocupación.
"""

from __future__ import annotations

import json
import platform as _sistema
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import AVISO_LABORATORIO, VERSION_PROTOCOLO, __version__
from . import calibracion, captura, decision, documentos, plataforma, replicas, revision, tablero
from .modelo import (
    CATEGORIAS,
    NOMBRE_CATEGORIA,
    PRIORIDADES,
    SEVERIDADES_ALERTA,
    Alerta,
    Evaluador,
    Inspeccion,
    Resultado,
    ResultadoPiso,
)
from .tablas import DIRECTORIO_TABLAS, VERSION_POR_DEFECTO, ErrorTablas, TablasCalibracion, cargar_tablas

RAIZ_CARE = Path(__file__).resolve().parents[1]
DIRECTORIO_CASOS = RAIZ_CARE / "casos" / "laboratorio"
DIRECTORIO_EVIDENCIA = RAIZ_CARE / "evidencia" / "campana_v0lab"
DIRECTORIO_DERIVADAS = DIRECTORIO_TABLAS / "derivadas"
NOMBRE_ESPERADOS = "esperados.json"
NOMBRE_BASE = "plataforma_laboratorio.sqlite"
ZONA_HORARIA = timezone(timedelta(hours=-5))
"""Hora legal de Colombia (UTC-5, sin horario de verano)."""
CREADO_POR = "precare.pipeline"
TABLAS_FALLN_COMPARACION: tuple[str, ...] = tuple(f"eta_falln_{clave}" for clave in calibracion.CALIBRADOS)
"""Tablas eta derivadas con fall_n con las que la campaña compara R (si existen): las de ``calibracion.CALIBRADOS``."""
MARCADOR_CAMPANA = ".campana_precare"
"""Archivo que marca un directorio como salida de una campaña: solo entonces se borran sus salidas anteriores."""
SALIDAS_CAMPANA: tuple[str, ...] = (
    NOMBRE_BASE,
    NOMBRE_BASE + "-journal",
    "documentos",
    "exportacion_csv",
    "edificaciones.geojson",
    "tablero.html",
    "reporte_laboratorio.json",
    "reporte_laboratorio.md",
)
"""Lo que la campaña escribe en su directorio de salida (y borra antes de empezar)."""
TIPOS_DOCUMENTO: tuple[str, ...] = ("ficha", "informe", "aviso")
FASES: tuple[str, ...] = ("captura", "replicas", "motor", "plataforma", "ficha", "informe", "aviso")
CLAVES_DESCRIPTIVAS: frozenset[str] = frozenset({"archivo", "cubre", "calculo", "clave_nivel"})
"""Claves de un caso de ``esperados.json`` que describen el caso y no son un resultado que comparar."""


class ErrorSalida(ValueError):
    """El directorio de salida de la campaña tiene datos ajenos que la campaña no debe borrar."""


class ErrorNivel(ValueError):
    """La inspección no puede tomar el nivel de réplicas de su zona; ``campo`` dice qué dato revisar."""

    def __init__(self, campo: str, mensaje: str) -> None:
        self.campo = campo
        super().__init__(mensaje)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _leer_json(ruta: Path | str) -> Any:
    return json.loads(Path(ruta).read_text(encoding="utf-8-sig"))


def zonas_de_tablas(tablas: TablasCalibracion) -> tuple[dict[str, replicas.Zona], str]:
    """Zonas de réplicas de la versión de las tablas y la versión de la tabla de zonas que se usó.

    Si el directorio de las tablas trae ``zonas_replicas.csv``, se usan esas zonas
    (y la versión de las tablas); si no, la tabla de zonas de la versión por defecto.
    """
    directorio = tablas.directorio
    if directorio is not None and (Path(directorio) / replicas.NOMBRE_TABLA_ZONAS).is_file():
        return replicas.cargar_zonas(Path(directorio)), tablas.version.split("+")[0]
    return replicas.cargar_zonas(), VERSION_POR_DEFECTO


def _envio_unico(datos: Any) -> dict[str, Any] | None:
    """El objeto del envío (sin el envoltorio OData) si el documento trae uno solo."""
    if isinstance(datos, dict) and "value" in datos and "__id" not in datos:
        valor = datos["value"]
        if isinstance(valor, list) and len(valor) == 1 and isinstance(valor[0], dict):
            return valor[0]
        return None
    return datos if isinstance(datos, dict) else None


def _leer_instante(texto: str) -> datetime:
    """Instante ISO 8601 (acepta «Z»); sin zona horaria se toma en hora de Colombia."""
    dt = datetime.fromisoformat(str(texto).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=ZONA_HORARIA)


def instante_envio(datos: Any) -> str | None:
    """Instante en que ODK Central recibió el envío (``__system.submissionDate``), en hora de Colombia.

    ``None`` si el documento no trae un solo envío o no tiene esa fecha.
    """
    envio = _envio_unico(datos)
    sistema = envio.get("__system") if envio is not None else None
    texto = sistema.get("submissionDate") if isinstance(sistema, dict) else None
    if not isinstance(texto, str) or not texto.strip():
        return None
    try:
        dt = datetime.fromisoformat(texto.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # ODK Central guarda las fechas del servidor en UTC
    return dt.astimezone(ZONA_HORARIA).isoformat(timespec="seconds")


def _ruta_registro(ruta: Path | str, raiz: Path | str | None) -> str:
    """Ruta que se guarda en la plataforma: relativa a ``raiz`` si está dentro de ella."""
    ruta = Path(ruta)
    if raiz is not None:
        try:
            return ruta.resolve().relative_to(Path(raiz).resolve()).as_posix()
        except ValueError:
            pass
    return ruta.as_posix()


def _segundos(t0: float) -> float:
    return round(time.perf_counter() - t0, 6)


def tablas_de_version(version: str) -> TablasCalibracion:
    """Carga las tablas con las que se calculó una ficha a partir del nombre de su versión.

    ``"v0-lab"`` es un directorio de ``care/tablas``; ``"v0-lab+eta_falln_thesis"``
    agrega la tabla eta derivada ``care/tablas/derivadas/eta_falln_thesis.csv``.
    """
    base, _, derivada = str(version).partition("+")
    eta = None
    if derivada:
        eta = DIRECTORIO_DERIVADAS / f"{derivada}.csv"
        if not eta.is_file():
            raise ErrorTablas(f"No existe la tabla derivada {eta} de la versión {version!r}")
    tablas = cargar_tablas(base, eta_alterna=eta)
    if tablas.version != version:
        raise ErrorTablas(f"Las tablas cargadas son {tablas.version!r} y no {version!r}")
    return tablas


def resultado_desde_dict(d: Mapping[str, Any]) -> Resultado:
    """Reconstruye un ``Resultado`` desde su diccionario (``Resultado.a_dict`` o la columna JSON de la ficha)."""
    datos = dict(d)
    datos["r_por_piso"] = [x if isinstance(x, ResultadoPiso) else ResultadoPiso(**x) for x in datos.get("r_por_piso") or []]
    datos["alertas"] = [x if isinstance(x, Alerta) else Alerta(**x) for x in datos.get("alertas") or []]
    campos = {f.name for f in fields(Resultado)}
    return Resultado(**{k: v for k, v in datos.items() if k in campos})


# ---------------------------------------------------------------------------
# Evento, nivel de réplicas y actividad
# ---------------------------------------------------------------------------


def asegurar_evento(conn: Any, evento_id: str, zonas: Mapping[str, replicas.Zona]) -> str:
    """Registra el evento con los datos de la tabla de zonas de réplicas (idempotente)."""
    if conn.execute("SELECT id FROM evento_sismico WHERE id = ?", (evento_id,)).fetchone() is not None:
        return evento_id
    zona = next((z for z in zonas.values() if z.evento_id == evento_id), None)
    if zona is None:
        raise plataforma.ErrorPlataforma(
            f"El evento {evento_id!r} no está registrado en la plataforma ni aparece en la tabla de zonas de réplicas"
        )
    return plataforma.registrar_evento(
        conn,
        evento_id,
        zona.fecha_principal,
        zona.magnitud_principal,
        descripcion="Sismo principal de la tabla de zonas de réplicas (escenario de laboratorio v0-lab)",
        fuente=f"tablas/{replicas.NOMBRE_TABLA_ZONAS} (escenario de laboratorio)",
        creado_por=CREADO_POR,
    )


def nivel_para_inspeccion(
    inspeccion: Inspeccion, zonas: Mapping[str, replicas.Zona], niveles: Mapping[str, str] | None = None
) -> tuple[dict[str, str], dict[str, Any]]:
    """Niveles de réplicas para la fecha de la inspección y lo que se sabe de su zona.

    Si ``niveles`` es ``None`` se calcula, para la fecha de la inspección y con la
    tabla de zonas (``replicas.nivel_zona``), el nivel de la zona de la
    inspección y el de la zona del municipio cuando es otra (para la advertencia
    ``zona_distinta_del_municipio``); las demás zonas no se calculan, así que una
    zona de otro evento posterior no rechaza la inspección. Si ``niveles`` se da,
    se usa tal cual (nivel fijado por el equipo; prevalece sobre el calculado).
    Devuelve ``(niveles, info)`` con ``info`` = ``zona``, ``nivel`` (``None`` si la
    zona no tiene nivel), ``fuente`` (``rj``, ``manual``, ``equipo`` o
    ``sin_nivel``), ``detalle`` (el de ``nivel_zona`` o ``None``) y
    ``zona_municipio``. Lanza :class:`ErrorNivel` si la fecha es anterior al
    sismo principal de la zona o si la zona es de otro evento que la inspección.
    """
    zona = (inspeccion.zona_replicas or "").strip()
    zona_mun = replicas.zona_de_municipio(zonas, inspeccion.edificacion.municipio_divipola)
    info: dict[str, Any] = {"zona": zona, "nivel": None, "fuente": "sin_nivel", "detalle": None, "zona_municipio": zona_mun}
    if niveles is not None:
        fijados = {str(k): str(v) for k, v in niveles.items()}
        if zona and fijados.get(zona):
            info.update(nivel=fijados[zona], fuente="equipo")
        return fijados, info
    calculados: dict[str, str] = {}
    propia = zonas.get(zona) if zona else None
    if propia is not None:
        if propia.evento_id != inspeccion.evento_id:
            raise ErrorNivel(
                "evento.evento_id",
                f"la inspección es del evento {inspeccion.evento_id} y la zona de réplicas «{zona}» es del evento "
                f"{propia.evento_id}: revise el evento o la zona de la inspección",
            )
        try:
            nivel, detalle = replicas.nivel_zona(propia, inspeccion.fecha)
        except ValueError as exc:
            raise ErrorNivel("evento.fecha_inspeccion", str(exc)) from exc
        calculados[zona] = nivel
        info.update(nivel=nivel, fuente=propia.modo, detalle=detalle)
    if zona_mun and zona_mun != zona and zona_mun in zonas:
        try:
            calculados[zona_mun] = replicas.nivel_zona(zonas[zona_mun], inspeccion.fecha)[0]
        except ValueError:
            pass  # el sismo de esa zona es posterior a la fecha: no hay nivel con que comparar
    return calculados, info


def registrar_actividad(
    conn: Any,
    inspeccion: Inspeccion,
    info: Mapping[str, Any],
    tablas: TablasCalibracion,
    version_zonas: str | None = None,
) -> int | None:
    """Registra (o reutiliza) la actividad de réplicas de la zona vigente en la fecha de la inspección.

    La actividad lleva su fuente («rj», «manual» o «equipo») y la versión de la
    tabla de zonas con que se calculó (``version_zonas``; por defecto la de las
    tablas): un nivel calculado y uno fijado por el equipo para la misma zona y
    el mismo día quedan como registros distintos.
    """
    if not info.get("nivel"):
        return None  # sin nivel asignado: la ficha usa el nivel por defecto y queda sin actividad
    version = version_zonas or tablas.version.split("+")[0]
    detalle = info.get("detalle")
    if detalle is not None:
        return plataforma.registrar_actividad_replicas(
            conn, inspeccion.evento_id, info["zona"], info["nivel"], detalle,
            detalle["vigencia_desde"], detalle["vigencia_hasta"], creado_por=CREADO_POR, version_tablas=version,
            fuente=str(info.get("fuente") or "rj"),
        )
    return plataforma.registrar_actividad_replicas(
        conn, inspeccion.evento_id, info["zona"], info["nivel"],
        {"fuente": "nivel fijado por el equipo para la fecha de la inspección"},
        inspeccion.fecha, None, creado_por=CREADO_POR, version_tablas=version, fuente="equipo",
    )


# ---------------------------------------------------------------------------
# Documentos
# ---------------------------------------------------------------------------


def _generar_documentos(
    conn: Any,
    ficha_id: int,
    inspeccion: Inspeccion,
    resultado: Resultado,
    tablas: TablasCalibracion,
    directorio: Path,
    compilar: bool,
    raiz_rutas: Path | str | None,
    tiempos: dict[str, float],
    *,
    revision_registro: Mapping[str, Any] | None = None,
    instante: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Ficha, informe y (si corresponde) aviso: los genera, los compila y registra cada uno (PDF o, sin PDF, .tex)."""
    generadores = {
        "ficha": documentos.generar_ficha,
        "informe": documentos.generar_informe,
        "aviso": documentos.generar_aviso,
    }
    salida: dict[str, dict[str, Any]] = {}
    for tipo in TIPOS_DOCUMENTO:
        t0 = time.perf_counter()
        doc = dict(
            generadores[tipo](
                inspeccion, resultado, tablas, directorio, compilar, revision=revision_registro, instante=instante
            )
        )
        doc["documento_id"] = None
        if doc.get("tex") is not None:
            ruta = doc["pdf"] or doc["tex"]
            huella = doc["sha256_pdf"] if doc["pdf"] else doc["sha256_tex"]
            doc["documento_id"] = plataforma.registrar_documento(
                conn, ficha_id, tipo, _ruta_registro(ruta, raiz_rutas), huella, creado_por=CREADO_POR
            )
        tiempos[tipo] = _segundos(t0)
        salida[tipo] = doc
    return salida


# ---------------------------------------------------------------------------
# Un envío
# ---------------------------------------------------------------------------


def procesar_envio(
    ruta_json: Path | str | Mapping[str, Any],
    tablas: TablasCalibracion,
    niveles: Mapping[str, str] | None,
    conn: Any,
    dir_docs: Path | str | None,
    compilar: bool = True,
    *,
    ahora: str | None = None,
    zonas: Mapping[str, replicas.Zona] | None = None,
    version_zonas: str | None = None,
    raiz_rutas: Path | str | None = None,
) -> dict[str, Any]:
    """Procesa un envío del formulario de punta a punta: captura, réplicas, motor, plataforma y documentos.

    ``niveles`` (zona → nivel) fija el nivel de réplicas; con ``None`` se calcula
    para la fecha de la inspección con la tabla de zonas (``zonas``; por defecto
    la de la versión de las tablas, :func:`zonas_de_tablas`, cuya versión se
    registra en la actividad, o ``version_zonas`` si se dan las zonas). ``conn``
    es una conexión de ``plataforma.abrir``: el evento se registra desde la
    tabla de zonas si falta, la versión de las tablas y la actividad de réplicas
    de la zona se registran (o reutilizan) y la ficha se guarda tal como la
    calculó el motor. Con ``dir_docs`` se escriben la ficha, el informe y, si
    corresponde, el aviso provisional (PDF si ``compilar`` y hay XeLaTeX) y se
    registran en la plataforma, con la ruta relativa a ``raiz_rutas`` si se da.
    ``ahora`` fija ``calculado_en`` (por defecto, la hora actual).

    Si la inspección ya estaba registrada con el mismo contenido (un reenvío o
    una resincronización con ODK Central), no se toca la plataforma ni se
    regeneran documentos: la ficha vigente puede haber pasado ya por la revisión
    de segundo nivel. La salida trae entonces ``existente`` = True y, en
    ``vigente``, la categoría, la prioridad, la causa, el estado y la revisión de
    la ficha registrada.

    Devuelve un diccionario con ``archivo``, ``aceptado``, ``errores``,
    ``fase_rechazo`` (captura, réplicas o plataforma, si se rechazó),
    ``inspeccion`` y ``resultado`` (objetos del modelo; ``resultado`` es el
    cálculo del motor), ``niveles``, ``nivel`` (zona, nivel, fuente, detalle y
    zona del municipio), ``ids`` (los de ``registrar_evaluacion``),
    ``existente``, ``vigente``, ``documentos`` y ``tiempos_s`` por fase. Un
    envío rechazado (captura, fecha anterior al sismo, evento o zona
    incoherentes o plataforma) no lanza excepción: vuelve con ``aceptado`` =
    False y los errores legibles.
    """
    t_total = time.perf_counter()
    tiempos: dict[str, float] = {}
    origen = None if isinstance(ruta_json, Mapping) else Path(ruta_json)
    salida: dict[str, Any] = {
        "archivo": origen.name if origen is not None else "(envío en memoria)",
        "aceptado": False,
        "errores": [],
        "fase_rechazo": None,
        "inspeccion": None,
        "resultado": None,
        "niveles": None,
        "nivel": None,
        "ids": None,
        "existente": False,
        "vigente": None,
        "documentos": {},
        "tiempos_s": tiempos,
    }

    def terminar(errores: list[str], fase: str | None = None) -> dict[str, Any]:
        salida["errores"] = list(errores)
        salida["aceptado"] = not errores
        salida["fase_rechazo"] = fase if errores else None
        tiempos["total"] = _segundos(t_total)
        return salida

    # 1. Captura.
    t0 = time.perf_counter()
    try:
        datos = dict(ruta_json) if isinstance(ruta_json, Mapping) else _leer_json(origen)
        if not isinstance(datos, dict):
            tiempos["captura"] = _segundos(t0)
            return terminar(
                [f"{salida['archivo']}: el documento debe ser un objeto JSON (un envío o una respuesta OData)"], "captura"
            )
        inspeccion = captura.leer_envio(datos)
    except UnicodeDecodeError as exc:
        tiempos["captura"] = _segundos(t0)
        return terminar([captura.texto_no_utf8(salida["archivo"], exc)], "captura")
    except json.JSONDecodeError as exc:
        tiempos["captura"] = _segundos(t0)
        return terminar([f"{salida['archivo']}: no es un JSON válido ({exc})"], "captura")
    except OSError as exc:
        tiempos["captura"] = _segundos(t0)
        return terminar([f"{salida['archivo']}: no se pudo leer el archivo ({exc.strerror or exc})"], "captura")
    except captura.ErrorEnvio as exc:
        tiempos["captura"] = _segundos(t0)
        return terminar(exc.errores, "captura")
    tiempos["captura"] = _segundos(t0)
    salida["inspeccion"] = inspeccion

    # 2. Nivel de réplicas de la zona en la fecha de la inspección.
    t0 = time.perf_counter()
    if zonas is None:
        zonas, version_zonas = zonas_de_tablas(tablas)
    try:
        niveles_fecha, info = nivel_para_inspeccion(inspeccion, zonas, niveles)
    except ErrorNivel as exc:
        tiempos["replicas"] = _segundos(t0)
        return terminar([f"{exc.campo}: {exc}"], "replicas")
    tiempos["replicas"] = _segundos(t0)
    salida["niveles"], salida["nivel"] = niveles_fecha, info

    # 3. Motor de cálculo.
    t0 = time.perf_counter()
    resultado = decision.evaluar(inspeccion, tablas, niveles_fecha, ahora=ahora, zona_municipio=info.get("zona_municipio"))
    tiempos["motor"] = _segundos(t0)
    salida["resultado"] = resultado

    # 4. Plataforma.
    t0 = time.perf_counter()
    try:
        asegurar_evento(conn, inspeccion.evento_id, zonas)
        version_id = plataforma.registrar_version_calibracion(conn, tablas, creado_por=CREADO_POR)
        previa = conn.execute("SELECT id FROM inspeccion WHERE id = ?", (inspeccion.id,)).fetchone()
        actividad_id = None if previa is not None else registrar_actividad(conn, inspeccion, info, tablas, version_zonas)
        salida["ids"] = plataforma.registrar_evaluacion(conn, inspeccion, resultado, actividad_id, version_id)
    except plataforma.ErrorPlataforma as exc:
        tiempos["plataforma"] = _segundos(t0)
        return terminar([f"plataforma: {exc}"], "plataforma")
    tiempos["plataforma"] = _segundos(t0)

    # 5. Documentos (solo para una ficha nueva: los de una ficha ya registrada no se rehacen).
    if salida["ids"].get("existente"):
        ficha = plataforma.obtener_ficha(conn, salida["ids"]["ficha_id"])
        salida["existente"] = True
        salida["vigente"] = {
            "ficha_id": ficha["id"],
            "categoria": ficha["categoria"],
            "prioridad": ficha["prioridad"],
            "causa": ficha["causa"],
            "estado": ficha["estado"],
            "revision_id": salida["ids"].get("revision_id"),
        }
        return terminar([])
    if dir_docs is not None:
        salida["documentos"] = _generar_documentos(
            conn, salida["ids"]["ficha_id"], inspeccion, resultado, tablas, Path(dir_docs), compilar, raiz_rutas, tiempos,
            instante=resultado.calculado_en,
        )
    return terminar([])


def aplicar_revision(
    conn: Any,
    ficha_id: int,
    inspeccion: Inspeccion,
    resultado: Resultado,
    revisor: Evaluador,
    categoria_revisor: str,
    concepto: str,
    fecha: str,
    tablas: TablasCalibracion,
    dir_docs: Path | str | None = None,
    compilar: bool = True,
    *,
    raiz_rutas: Path | str | None = None,
    remite_evaluacion_detallada: bool = False,
) -> dict[str, Any]:
    """Aplica la revisión de segundo nivel a una ficha registrada y regenera sus documentos.

    Usa ``revision.aplicar_concepto`` con la edificación de la inspección (la
    prioridad sale de su uso real), registra el resultado con
    ``plataforma.registrar_revision`` (con la copia revisada, la resolución de
    cada alerta y, si quien hizo la inspección no es ingeniero con matrícula,
    la firma del revisor) y comprueba que la ficha guardada quede con la misma
    categoría, prioridad, causa, estado y firma que la copia revisada. Con
    ``dir_docs`` escribe la ficha y el informe ya emitidos, con el concepto del
    revisor adjunto (el aviso provisional ya no corresponde; el que estuvo
    vigente se conserva). Devuelve ``revision_id``, ``registro``, ``resultado``
    (la copia revisada), ``documentos`` y ``tiempos_s``.
    """
    t_total = time.perf_counter()
    tiempos: dict[str, float] = {}
    t0 = time.perf_counter()
    nuevo, registro = revision.aplicar_concepto(
        resultado, revisor, categoria_revisor, concepto, fecha, tablas, edificacion=inspeccion.edificacion
    )
    tiempos["concepto"] = _segundos(t0)
    t0 = time.perf_counter()
    datos = {**registro, "prioridad": nuevo.prioridad}
    if remite_evaluacion_detallada:
        datos["remite_evaluacion_detallada"] = True
    revision_id = plataforma.registrar_revision(conn, ficha_id, datos, revisor=revisor, resultado=nuevo)
    guardada = plataforma.obtener_ficha(conn, ficha_id)
    distintos = [
        campo
        for campo in ("categoria", "prioridad", "causa", "estado", "aviso_provisional")
        if guardada[campo] != getattr(nuevo, campo)
    ]
    if registro.get("firma_revisor") and guardada["firma_matricula"] != (revisor.matricula or "").strip():
        distintos.append("firma")
    if distintos:
        raise RuntimeError(
            f"La ficha {ficha_id} quedó en la plataforma distinta de la copia revisada en: {', '.join(distintos)}"
        )
    tiempos["plataforma"] = _segundos(t0)
    docs: dict[str, dict[str, Any]] = {}
    if dir_docs is not None:
        docs = _generar_documentos(
            conn, ficha_id, inspeccion, nuevo, tablas, Path(dir_docs), compilar, raiz_rutas, tiempos,
            revision_registro=registro, instante=fecha,
        )
    tiempos["total"] = _segundos(t_total)
    return {"revision_id": revision_id, "registro": registro, "resultado": nuevo, "documentos": docs, "tiempos_s": tiempos}


def tablas_de_ficha(conn: Any, ficha_id: int) -> TablasCalibracion:
    """Las tablas exactas con que se calculó una ficha, reconstruidas desde su versión de calibración registrada."""
    fila = conn.execute("SELECT version_id FROM ficha_decision WHERE id = ?", (ficha_id,)).fetchone()
    if fila is None:
        raise plataforma.ErrorPlataforma(f"No existe la ficha {ficha_id}")
    return plataforma.tablas_registradas(conn, fila[0])


# ---------------------------------------------------------------------------
# Campaña de laboratorio
# ---------------------------------------------------------------------------


def _limpiar_salida(directorio: Path) -> None:
    """Borra las salidas de una campaña anterior (solo los archivos y carpetas que escribe la campaña).

    Solo borra si el directorio es la salida de una campaña anterior (tiene el
    marcador ``MARCADOR_CAMPANA`` o ``reporte_laboratorio.json``) o si no tiene
    ninguna de esas salidas; si tiene, por ejemplo, una carpeta ``documentos``
    ajena, lanza :class:`ErrorSalida` sin tocar nada. Deja escrito el marcador.
    """
    directorio.mkdir(parents=True, exist_ok=True)
    presentes = [n for n in SALIDAS_CAMPANA if (directorio / n).exists()]
    de_campana = (directorio / MARCADOR_CAMPANA).is_file() or (directorio / "reporte_laboratorio.json").is_file()
    if presentes and not de_campana:
        raise ErrorSalida(
            f"El directorio {directorio} tiene {', '.join(presentes)} pero no es la salida de una campaña de pre-CaRe "
            f"(falta {MARCADOR_CAMPANA} o reporte_laboratorio.json): la campaña no borra datos ajenos; elija un "
            "directorio vacío o el de una campaña anterior"
        )
    for nombre in SALIDAS_CAMPANA:
        ruta = directorio / nombre
        if ruta.is_dir():
            shutil.rmtree(ruta)
        elif ruta.exists():
            ruta.unlink()
    (directorio / MARCADOR_CAMPANA).write_text(
        f"{AVISO_LABORATORIO}\nSalida de una campaña de laboratorio de pre-CaRe: la campaña siguiente borra y reescribe "
        f"aquí {', '.join(SALIDAS_CAMPANA)}.\n",
        encoding="utf-8",
    )


def _edificacion_sintetica(clase: str) -> Inspeccion:
    """Vivienda de un piso con 4 columnas dúctiles por dirección, todas en ``clase`` y con foto (comparación con fall_n)."""
    from .modelo import Edificacion, Elemento
    from .modelo import Evaluador as _Evaluador

    edificacion = Edificacion(
        id="SINTETICA", nombre="Edificación sintética de laboratorio", municipio_divipola="27001", municipio="Quibdó",
        departamento="Chocó", uso="vivienda", sistema="portico_cr", taxonomia_gem="CR+CIP/LFM/HBET:1", pisos=1,
        epoca="nsr98", lat=5.682166, lon=-76.638144,
    )
    elementos = [
        Elemento(f"P1-{d}-{i}", 1, d, "columna_ductil", clase, fotos=[f"s{d}{i}.jpg"]) for d in ("X", "Y") for i in range(4)
    ]
    return Inspeccion(
        id=f"SINTETICA-{clase}", edificacion=edificacion,
        evaluador=_Evaluador("EV-SINT", "Evaluación sintética", "ingeniero", "LAB-0000"),
        evento_id="SGC-20260810", fecha="2026-10-21", zona_replicas="sintetica", elementos=elementos,
    )


def _sinteticos_falln(tablas_por_nombre: Mapping[str, TablasCalibracion]) -> list[dict[str, Any]]:
    """Por clase de daño I a V: R, banda, categoría con nivel bajo, medio y alto y alertas de R con cada tabla."""
    filas = []
    for clase in ("I", "II", "III", "IV", "V"):
        insp = _edificacion_sintetica(clase)
        fila: dict[str, Any] = {"clase": clase}
        for nombre, tablas in tablas_por_nombre.items():
            categorias = {}
            alertas_r: list[str] = []
            r_min = banda = None
            for nivel in ("bajo", "medio", "alto"):
                res = decision.evaluar(insp, tablas, {"sintetica": nivel}, ahora="2026-10-21T12:00:00-05:00")
                categorias[nivel] = res.categoria
                r_min, banda = res.r_min, res.banda
                if nivel == "medio":
                    alertas_r = sorted({a.codigo for a in res.alertas if a.codigo in ("r_fuera_de_rango", "clase_incompatible_categoria")})
            fila[nombre] = {"r_min": r_min, "banda": banda, "categorias": categorias, "alertas": alertas_r}
        filas.append(fila)
    return filas


def _comparar_con_tablas_falln(procesados: list[dict[str, Any]], tablas_base: TablasCalibracion | None = None) -> dict[str, Any]:
    """R y categoría de los casos con columnas dúctiles con las tablas eta derivadas de fall_n (en memoria).

    Agrega edificaciones sintéticas con todas las columnas dúctiles en una misma
    clase, para que se vea el efecto de cada tabla en cada clase.
    """
    alternas: dict[str, TablasCalibracion] = {}
    for nombre in TABLAS_FALLN_COMPARACION:
        ruta = DIRECTORIO_DERIVADAS / f"{nombre}.csv"
        if ruta.is_file():
            alternas[nombre] = cargar_tablas(eta_alterna=ruta)
    filas = []
    for r in procesados:
        if not r["aceptado"] or not any(e.tipo == "columna_ductil" for e in r["inspeccion"].elementos):
            continue
        res = r["resultado"]
        fila: dict[str, Any] = {
            "caso": r["caso"],
            "v0-lab": {"version": res.version_tablas, "r_min": res.r_min, "banda": res.banda, "categoria": res.categoria},
        }
        for nombre, tablas in alternas.items():
            otra = decision.evaluar(
                r["inspeccion"], tablas, r["niveles"], ahora=res.calculado_en,
                zona_municipio=(r.get("nivel") or {}).get("zona_municipio"),
            )
            fila[nombre] = {"version": otra.version_tablas, "r_min": otra.r_min, "banda": otra.banda, "categoria": otra.categoria}
        filas.append(fila)
    eta = {n: {c: t.eta["columna_ductil"][c] for c in t.eta["columna_ductil"]} for n, t in alternas.items()}
    base = tablas_base if tablas_base is not None else cargar_tablas()
    sinteticos = _sinteticos_falln({"v0-lab": base, **alternas}) if alternas else []
    retirados = {clave: calibracion.motivo_retiro(clave) for clave in calibracion.RETIRADOS}
    return {"tablas": list(alternas), "eta_columna_ductil": eta, "casos": filas, "sinteticos": sinteticos,
            "retirados": retirados}


def _codigos(alertas: Iterable[Any]) -> list[str]:
    return sorted(a.codigo if isinstance(a, Alerta) else a["codigo"] for a in alertas)


def _diferencias_caso(r: Mapping[str, Any], esperado: Mapping[str, Any]) -> list[str]:
    """Diferencias entre lo obtenido para un caso y lo esperado (vacía si coincide).

    Compara todas las claves de resultado de ``esperados.json``; una clave que no
    es descriptiva (``CLAVES_DESCRIPTIVAS``) ni se sabe comparar es una
    diferencia, para que un valor esperado nunca se ignore en silencio.
    """
    dif: list[str] = []
    if bool(esperado.get("aceptado", True)) != r["aceptado"]:
        return [f"aceptado: se esperaba {esperado.get('aceptado', True)} y se obtuvo {r['aceptado']}"]
    if not r["aceptado"]:
        texto = "\n".join(r["errores"])
        dif += [f"falta el error que contiene {e!r}" for e in esperado.get("errores_contienen", []) if e not in texto]
        if "n_errores" in esperado and esperado["n_errores"] != len(r["errores"]):
            dif.append(f"n_errores: se esperaban {esperado['n_errores']} y hay {len(r['errores'])}")
        if "fase_rechazo" in esperado and esperado["fase_rechazo"] != r.get("fase_rechazo"):
            dif.append(f"fase_rechazo: se esperaba {esperado['fase_rechazo']!r} y se obtuvo {r.get('fase_rechazo')!r}")
        conocidas = CLAVES_DESCRIPTIVAS | {"aceptado", "errores_contienen", "n_errores", "fase_rechazo"}
        dif += [f"clave desconocida en esperados.json: {k!r}" for k in esperado if k not in conocidas]
        return dif
    res: Resultado = r["resultado"]
    ins: Inspeccion = r["inspeccion"]
    ev = ins.evaluador
    obtenido = {
        "aceptado": True,
        "inspeccion_id": ins.id,
        "edificacion_id": ins.edificacion.id,
        "municipio_divipola": ins.edificacion.municipio_divipola,
        "fecha": ins.fecha,
        "calculado_en": res.calculado_en,
        "firma": {"nombre": ev.nombre, "rol": ev.rol, "matricula": ev.matricula},
        "zona": ins.zona_replicas,
        "nivel_replicas": res.nivel_replicas,
        "piso_critico": res.piso_critico,
        "direccion_critica": res.direccion_critica,
        "banda": res.banda,
        "categoria_r": res.categoria_r,
        "categoria_prevalentes": res.categoria_prevalentes,
        "categoria_no_estructural": res.categoria_no_estructural,
        "categoria": res.categoria,
        "causa": res.causa,
        "prioridad": res.prioridad,
        "requiere_segundo_nivel": res.requiere_segundo_nivel,
        "aviso_provisional": res.aviso_provisional,
        "estado": res.estado,
        "alertas": _codigos(res.alertas),
        "con_medida_inmediata": bool(res.medida_inmediata.strip()),
    }
    for clave, valor in obtenido.items():
        if clave in esperado and esperado[clave] != valor:
            dif.append(f"{clave}: se esperaba {esperado[clave]!r} y se obtuvo {valor!r}")
    if "r_min" in esperado:
        if (esperado["r_min"] is None) != (res.r_min is None) or (
            res.r_min is not None and abs(res.r_min - esperado["r_min"]) > 1e-9
        ):
            dif.append(f"r_min: se esperaba {esperado['r_min']!r} y se obtuvo {res.r_min!r}")
    if "r_por_piso" in esperado:
        esp_lista = esperado["r_por_piso"]
        obt_lista = [
            {"piso": x.piso, "direccion": x.direccion, "r": x.r, "n_elementos": x.n_elementos, "q_total": x.q_total}
            for x in res.r_por_piso
        ]
        if len(esp_lista) != len(obt_lista):
            dif.append(f"r_por_piso: se esperaban {len(esp_lista)} grupos de piso y dirección y hay {len(obt_lista)}")
        for e, o in zip(esp_lista, obt_lista):
            for clave, valor in e.items():
                if clave not in o:
                    dif.append(f"r_por_piso: clave desconocida en esperados.json: {clave!r}")
                elif clave in ("r", "q_total"):
                    if abs(float(valor) - float(o[clave])) > 1e-9:
                        dif.append(f"r_por_piso {e.get('piso')}-{e.get('direccion')}.{clave}: se esperaba {valor!r} y se obtuvo {o[clave]!r}")
                elif valor != o[clave]:
                    dif.append(f"r_por_piso {e.get('piso')}-{e.get('direccion')}.{clave}: se esperaba {valor!r} y se obtuvo {o[clave]!r}")
    conocidas = CLAVES_DESCRIPTIVAS | set(obtenido) | {"r_min", "r_por_piso"}
    dif += [f"clave desconocida en esperados.json: {k!r}" for k in esperado if k not in conocidas]
    return dif


def _diferencias_revision(r: Mapping[str, Any], esperado: Mapping[str, Any]) -> list[str]:
    """Diferencias de una revisión con su resultado esperado; una clave esperada desconocida es una diferencia."""
    nuevo: Resultado = r["resultado"]
    obtenido = {
        "categoria_final": r["registro"]["categoria_final"],
        "discrepancia": r["registro"]["discrepancia"],
        "dentro_de_plazo": r["registro"]["dentro_de_plazo"],
        "prioridad_final": nuevo.prioridad,
        "estado_final": nuevo.estado,
        "causa_final": nuevo.causa,
        "firma_revisor": bool(r["registro"].get("firma_revisor", False)),
    }
    dif = [
        f"{clave}: se esperaba {esperado[clave]!r} y se obtuvo {valor!r}"
        for clave, valor in obtenido.items()
        if clave in esperado and esperado[clave] != valor
    ]
    dif += [f"clave desconocida en el resultado esperado de la revisión: {k!r}" for k in esperado if k not in obtenido]
    return dif


def _paginas_pdf(ruta: Path | None) -> int | None:
    if ruta is None:
        return None
    texto = documentos.extraer_texto_pdf(ruta)
    if texto is None:
        return None
    return len([p for p in texto.split("\f") if p.strip()])


def _resumen_documento(doc: Mapping[str, Any], raiz: Path) -> dict[str, Any] | None:
    if doc.get("tex") is None:
        return None
    pdf: Path | None = doc.get("pdf")
    return {
        "tex": _ruta_registro(doc["tex"], raiz),
        "pdf": _ruta_registro(pdf, raiz) if pdf else None,
        "bytes_tex": Path(doc["tex"]).stat().st_size,
        "bytes_pdf": pdf.stat().st_size if pdf else None,
        "paginas": _paginas_pdf(pdf),
        "sha256_pdf": doc.get("sha256_pdf"),
        "documento_id": doc.get("documento_id"),
    }


def _git(*args: str) -> str | None:
    """Salida de una orden git de solo lectura sobre el árbol de ``care/`` (``None`` si falla)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(RAIZ_CARE), *args], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_revision() -> str | None:
    """Revisión del árbol de trabajo y si ``care/`` tiene cambios sin confirmar, o ``None`` sin git."""
    revision_head = _git("rev-parse", "--short=12", "HEAD")
    if not revision_head:
        return None
    cambios = _git("status", "--porcelain", "--untracked-files=all", "--", str(RAIZ_CARE))
    return f"{revision_head} (care/ con cambios sin confirmar)" if cambios else revision_head


def _estadistica(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {"n": 0, "total": 0.0, "media": 0.0, "minimo": 0.0, "maximo": 0.0}
    return {
        "n": len(valores),
        "total": round(sum(valores), 6),
        "media": round(sum(valores) / len(valores), 6),
        "minimo": round(min(valores), 6),
        "maximo": round(max(valores), 6),
    }


def _faltan_textos(rep_documentos: Iterable[Mapping[str, Any] | None]) -> list[str]:
    """Rutas de los PDF que existen pero de los que pdftotext no sacó texto (se cuentan como falla)."""
    if documentos.encontrar_pdftotext() is None:
        return []
    return [d["pdf"] for d in rep_documentos if d and d.get("pdf") and d.get("paginas") is None]


def _instante_de_archivo(ruta: Path) -> str | None:
    try:
        return instante_envio(_leer_json(ruta))
    except (OSError, ValueError):  # JSON ilegible: la captura lo rechaza después
        return None


def campana_laboratorio(
    dir_casos: Path | str = DIRECTORIO_CASOS,
    dir_salida: Path | str = DIRECTORIO_EVIDENCIA,
    compilar: bool = True,
    *,
    ahora: str | None = None,
    tablas: TablasCalibracion | None = None,
    esperados: Path | str | None = None,
) -> dict[str, Any]:
    """Corre la campaña de laboratorio con los envíos de ``dir_casos`` y escribe sus salidas en ``dir_salida``.

    Registra el evento y la versión de las tablas, procesa cada envío (en orden
    de nombre de archivo; ``esperados.json`` no es un envío) con el reloj de su
    recepción en ODK Central, aplica las revisiones de segundo nivel definidas en
    ``esperados.json`` (en orden de fecha), exporta CSV y GeoJSON, genera el
    tablero, mide los tiempos de cada fase, compara cada caso con los valores
    calculados a mano de ``esperados.json`` y escribe ``reporte_laboratorio.json``
    y ``reporte_laboratorio.md``. ``ahora`` es el instante de corte para la cola
    de revisión y el tablero (por defecto, ``corte`` de ``esperados.json`` o la
    hora actual). Borra antes las salidas de una campaña anterior en
    ``dir_salida`` (solo ``SALIDAS_CAMPANA``). Devuelve el reporte.
    """
    t_campana = time.perf_counter()
    inicio_real = datetime.now(timezone.utc)
    dir_casos, dir_salida = Path(dir_casos), Path(dir_salida)
    tablas = tablas if tablas is not None else cargar_tablas()
    zonas, version_zonas = zonas_de_tablas(tablas)
    ruta_esperados = Path(esperados) if esperados is not None else dir_casos / NOMBRE_ESPERADOS
    plan: dict[str, Any] = _leer_json(ruta_esperados) if ruta_esperados.is_file() else {}
    corte = ahora or plan.get("corte") or datetime.now(ZONA_HORARIA).isoformat(timespec="seconds")
    archivos = sorted(p for p in dir_casos.glob("*.json") if p.name != NOMBRE_ESPERADOS)
    if not archivos:
        raise FileNotFoundError(f"No hay envíos (*.json) en {dir_casos}")

    _limpiar_salida(dir_salida)
    dir_docs = dir_salida / "documentos"
    ruta_base = dir_salida / NOMBRE_BASE
    conn = plataforma.abrir(ruta_base)
    try:
        t0 = time.perf_counter()
        for evento_id in sorted({z.evento_id for z in zonas.values()}):
            asegurar_evento(conn, evento_id, zonas)
        version_id = plataforma.registrar_version_calibracion(conn, tablas, creado_por=CREADO_POR)
        t_registro_inicial = _segundos(t0)

        procesados: list[dict[str, Any]] = []
        for ruta in archivos:
            r = procesar_envio(
                ruta,
                tablas,
                None,
                conn,
                dir_docs / ruta.stem,
                compilar,
                ahora=_instante_de_archivo(ruta),
                zonas=zonas,
                version_zonas=version_zonas,
                raiz_rutas=dir_salida,
            )
            r["caso"] = ruta.stem
            r["revision"] = None
            procesados.append(r)
        por_caso = {r["caso"]: r for r in procesados}

        revisiones: list[dict[str, Any]] = []
        errores_revision: list[str] = []
        for plan_rev in sorted(plan.get("revisiones", []), key=lambda x: _leer_instante(x["fecha"])):
            caso = por_caso.get(plan_rev["caso"])
            if caso is None or not caso["aceptado"]:
                errores_revision.append(f"{plan_rev['caso']}: el caso no existe o fue rechazado; la revisión no se aplica")
                continue
            r = aplicar_revision(
                conn,
                caso["ids"]["ficha_id"],
                caso["inspeccion"],
                caso["resultado"],
                Evaluador(**plan_rev["revisor"]),
                plan_rev["categoria_revisor"],
                plan_rev["concepto"],
                plan_rev["fecha"],
                tablas,
                dir_docs / caso["caso"] / "revisada",
                compilar,
                raiz_rutas=dir_salida,
                remite_evaluacion_detallada=bool(plan_rev.get("remite_evaluacion_detallada", False)),
            )
            r["caso"] = caso["caso"]
            r["plan"] = plan_rev
            caso["revision"] = r
            revisiones.append(r)

        t0 = time.perf_counter()
        rutas_csv = plataforma.exportar_csv(conn, dir_salida / "exportacion_csv")
        ruta_geojson = plataforma.exportar_geojson(conn, dir_salida / "edificaciones.geojson")
        t_exportacion = _segundos(t0)
        t0 = time.perf_counter()
        ruta_tablero = tablero.generar_tablero(conn, dir_salida / "tablero.html", ahora=corte)
        t_tablero = _segundos(t0)
        cola = plataforma.cola_revision(conn, ahora=corte)
        resumen_plataforma = plataforma.resumen(conn)
        huellas = plataforma.verificar_huellas(conn)
        claves_foraneas = conn.execute("PRAGMA foreign_key_check").fetchall()
        integridad = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conteo_tablas = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in plataforma.TABLAS}
        evidencias_sin_huella = conn.execute("SELECT count(*) FROM evidencia WHERE huella_archivo IS NULL").fetchone()[0]
        repetidas = [
            fila[0]
            for fila in conn.execute(
                "SELECT edificacion_id FROM inspeccion GROUP BY edificacion_id HAVING count(*) > 1 ORDER BY edificacion_id"
            )
        ]
        historiales = {e: plataforma.historial(conn, e) for e in repetidas}
    finally:
        conn.close()

    comparacion_falln = _comparar_con_tablas_falln(procesados, tablas)
    reporte = _armar_reporte(
        procesados=procesados,
        revisiones=revisiones,
        errores_revision=errores_revision,
        plan=plan,
        corte=corte,
        tablas=tablas,
        version_id=version_id,
        dir_casos=dir_casos,
        dir_salida=dir_salida,
        compilar=compilar,
        inicio_real=inicio_real,
        tiempos_generales={
            "registro_inicial": t_registro_inicial,
            "exportacion_csv_geojson": t_exportacion,
            "tablero": t_tablero,
        },
        cola=cola,
        resumen_plataforma=resumen_plataforma,
        huellas=huellas,
        claves_foraneas=len(claves_foraneas),
        integridad=integridad,
        conteo_tablas=conteo_tablas,
        evidencias_sin_huella=evidencias_sin_huella,
        historiales=historiales,
        comparacion_falln=comparacion_falln,
        salidas={
            "base": ruta_base,
            "csv": rutas_csv,
            "geojson": ruta_geojson,
            "tablero": ruta_tablero,
            "documentos": dir_docs,
        },
    )
    reporte["tiempos"]["campana_s"] = _segundos(t_campana)
    (dir_salida / "reporte_laboratorio.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    (dir_salida / "reporte_laboratorio.md").write_text(reporte_markdown(reporte), encoding="utf-8", newline="\n")
    return reporte


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------


def _resumen_caso(r: Mapping[str, Any], raiz: Path) -> dict[str, Any]:
    tiempos = dict(r["tiempos_s"])
    base: dict[str, Any] = {"caso": r["caso"], "archivo": r["archivo"], "aceptado": r["aceptado"], "tiempos_s": tiempos}
    if not r["aceptado"]:
        base["errores"] = list(r["errores"])
        base["fase_rechazo"] = r.get("fase_rechazo")
        return base
    ins: Inspeccion = r["inspeccion"]
    res: Resultado = r["resultado"]
    e = ins.edificacion
    detalle = (r.get("nivel") or {}).get("detalle") or {}
    severidades = Counter(a.severidad for a in res.alertas)
    rev = r.get("revision")
    final: Resultado = rev["resultado"] if rev else res
    base.update(
        {
            "inspeccion_id": ins.id,
            "edificacion_id": e.id,
            "edificacion": e.nombre,
            "municipio": e.municipio,
            "municipio_divipola": e.municipio_divipola,
            "departamento": e.departamento,
            "uso": e.uso,
            "sistema": e.sistema,
            "fecha": ins.fecha,
            "calculado_en": res.calculado_en,
            "zona": ins.zona_replicas,
            "nivel_replicas": res.nivel_replicas,
            "fuente_nivel": (r.get("nivel") or {}).get("fuente"),
            "probabilidad_replica": detalle.get("probabilidad"),
            "n_elementos": len(ins.elementos),
            "r_min": res.r_min,
            "piso_critico": res.piso_critico,
            "direccion_critica": res.direccion_critica,
            "banda": res.banda,
            "categoria_r": res.categoria_r,
            "categoria_prevalentes": res.categoria_prevalentes,
            "categoria_no_estructural": res.categoria_no_estructural,
            "categoria_evaluador": res.categoria,
            "causa": res.causa,
            "prioridad_inicial": res.prioridad,
            "requiere_segundo_nivel": res.requiere_segundo_nivel,
            "aviso_provisional": res.aviso_provisional,
            "estado_inicial": res.estado,
            "alertas": _codigos(res.alertas),
            "alertas_por_severidad": {s: severidades.get(s, 0) for s in SEVERIDADES_ALERTA},
            "medida_inmediata": res.medida_inmediata,
            "categoria_final": final.categoria,
            "prioridad_final": final.prioridad,
            "estado_final": final.estado,
            "version_tablas": res.version_tablas,
            "huella_entrada": res.huella_entrada,
            "ficha_id": (r.get("ids") or {}).get("ficha_id"),
            "documentos": {t: _resumen_documento(d, raiz) for t, d in r["documentos"].items()},
            "revision": None,
        }
    )
    if rev:
        base["revision"] = {
            **rev["registro"],
            "revision_id": rev["revision_id"],
            "prioridad_final": final.prioridad,
            "documentos": {t: _resumen_documento(d, raiz) for t, d in rev["documentos"].items()},
            "tiempos_s": dict(rev["tiempos_s"]),
        }
    return base


def _cuestiones_operativas(rep: Mapping[str, Any]) -> list[str]:
    """Observaciones de operación deducidas de los datos de la campaña."""
    notas: list[str] = []
    t = rep["tiempos"]
    casos = rep["casos"]
    aceptados = [c for c in casos if c["aceptado"]]
    docs = t["fases"]
    t_docs = sum(docs[f]["total"] for f in ("ficha", "informe", "aviso")) + t["revisiones"]["documentos_total"]
    t_resto = sum(docs[f]["total"] for f in ("captura", "replicas", "motor", "plataforma"))
    if rep["compilacion"]["pdf"]:
        pdfs = rep["almacenamiento"]["documentos"]["pdf"]
        notas.append(
            f"La generación y compilación de documentos tomó {_num(t_docs, 1)} s, el "
            f"{_num(100.0 * t_docs / max(t_docs + t_resto, 1e-9), 1)} % del tiempo de proceso de los casos; captura, "
            f"réplicas, motor y plataforma sumaron {_num(1000.0 * t_resto, 0)} ms para {len(aceptados)} casos. "
            f"Se compilaron {pdfs['n']} PDF (media {_num(rep['compilacion']['segundos_por_pdf'], 2)} s por documento): la "
            "compilación con XeLaTeX es el cuello de botella y es la primera candidata a paralelizar o a "
            "hacerse en segundo plano."
        )
    else:
        notas.append("La campaña corrió sin compilar PDF (solo .tex): los tiempos de documentos no incluyen XeLaTeX.")
    fallidas = rep["compilacion"]["fallidas"]
    if fallidas:
        ejemplos = ", ".join(fallidas[:3]) + (f" y {len(fallidas) - 3} más" if len(fallidas) > 3 else "")
        notas.append(
            f"{_cuenta(len(fallidas), 'documento no compiló', 'documentos no compilaron')} ({ejemplos}); el .tex queda "
            "registrado en su lugar y el .log junto a él."
        )
    sin_texto = rep["compilacion"].get("sin_texto") or []
    if sin_texto:
        notas.append(
            f"{_cuenta(len(sin_texto), 'PDF no dio texto', 'PDF no dieron texto')} con pdftotext ({', '.join(sin_texto[:3])}"
            + (f" y {len(sin_texto) - 3} más" if len(sin_texto) > 3 else "")
            + "): se cuentan como falla y sus páginas no entran en la tabla de documentos."
        )
    for c in casos:
        if not c["aceptado"]:
            fase = c.get("fase_rechazo") or "captura"
            errores = _cuenta(len(c["errores"]), "error legible", "errores legibles")
            if fase == "captura":
                notas.append(
                    f"El envío {c['archivo']} se rechazó en la captura con {errores} («{c['errores'][0]}»); no llegó "
                    "al motor ni a la plataforma."
                )
            elif fase == "replicas":
                notas.append(
                    f"El envío {c['archivo']} se rechazó al asignar el nivel de réplicas de su zona con {errores} "
                    f"(«{c['errores'][0]}»); no llegó al motor ni a la plataforma."
                )
            else:
                notas.append(
                    f"El envío {c['archivo']} pasó la captura y el motor calculó su ficha, pero la plataforma la rechazó "
                    f"con {errores} («{c['errores'][0]}»): no quedó registrada."
                )
    sin_nivel = [c["caso"] for c in aceptados if "zona_sin_nivel" in c["alertas"]]
    if sin_nivel:
        verbo = "usó" if len(sin_nivel) == 1 else "usaron"
        notas.append(
            f"{_cuenta(len(sin_nivel), 'inspección sin zona de réplicas', 'inspecciones sin zona de réplicas')} "
            f"({', '.join(sin_nivel)}) {verbo} el nivel por defecto «alto» con alerta: el equipo debe asignar la zona "
            "antes de la revisión."
        )
    if rep["almacenamiento"]["evidencias_sin_huella"]:
        notas.append(
            f"Las {rep['almacenamiento']['evidencias_sin_huella']} evidencias fotográficas se registraron sin huella del "
            "archivo: en el laboratorio no hay servidor ODK Central y los envíos traen solo el nombre de cada foto. "
            "En el proyecto, la descarga de adjuntos debe ir antes del registro para sellar cada foto con su SHA-256."
        )
    firmadas = [r["caso"] for r in rep["revisiones"]["aplicadas"] if r.get("firma_revisor")]
    if firmadas:
        notas.append(
            f"Firma del revisor: en {', '.join(firmadas)} quien hizo la inspección no es ingeniero con matrícula; la "
            "ficha emitida tras la revisión la firma el (la) revisor(a), que resolvió la alerta bloqueante."
        )
    fuera = [r["caso"] for r in rep["revisiones"]["aplicadas"] if not r["dentro_de_plazo"]]
    if fuera:
        notas.append(f"Revisiones fuera del plazo de 24 h: {', '.join(fuera)} (quedan marcadas en la plataforma y en la ficha).")
    discrepancias = [r for r in rep["revisiones"]["aplicadas"] if r["discrepancia"]]
    if discrepancias:
        partes = [
            f"{r['caso']} ({r['categoria_evaluador']} → revisor {r['categoria_revisor']} → final {r['categoria_final']})"
            for r in discrepancias
        ]
        notas.append(f"Discrepancias entre evaluador y revisor: {'; '.join(partes)}; en todas prevaleció la más restrictiva.")
    pendientes = rep["cola_revision"]
    if pendientes:
        vencidas = [f["caso"] for f in pendientes if f["vencida"]]
        notas.append(
            f"Al corte ({rep['reloj']['corte']}) "
            + ("queda " if len(pendientes) == 1 else "quedan ")
            + _cuenta(len(pendientes), "ficha", "fichas")
            + " en la cola de revisión"
            + (f", {len(vencidas)} con el plazo vencido ({', '.join(vencidas)})" if vencidas else "")
            + ": la cola del tablero las ordena por prioridad, categoría y vencimiento."
        )
    for edificacion, entradas in rep["reinspecciones"].items():
        cambios = " → ".join(f"{e['fecha']}: {e['categoria']} (nivel {e['nivel_replicas']})" for e in entradas)
        notas.append(
            f"La edificación {edificacion} tiene {len(entradas)} inspecciones ({cambios}); el GeoJSON y el tablero "
            "muestran la última y el historial conserva todas."
        )
    notas.append(
        "Ningún informe se marcó como entregado: en el laboratorio no hay ocupantes, así que el indicador de entrega "
        "de informes de la plataforma queda en 0 %."
    )
    n = max(len(aceptados), 1)
    notas.append(
        f"La base SQLite ocupa {_num(rep['almacenamiento']['base_bytes'] / 1024.0, 1)} KiB para {len(aceptados)} fichas "
        f"(unos {_num(rep['almacenamiento']['base_bytes'] / 1024.0 / n, 1)} KiB por ficha con sus elementos, evidencias, "
        "revisiones y documentos registrados)."
    )
    return notas


def _armar_reporte(**k: Any) -> dict[str, Any]:
    procesados: list[dict[str, Any]] = k["procesados"]
    revisiones: list[dict[str, Any]] = k["revisiones"]
    plan: Mapping[str, Any] = k["plan"]
    dir_salida: Path = k["dir_salida"]
    tablas: TablasCalibracion = k["tablas"]
    casos = [_resumen_caso(r, dir_salida) for r in procesados]
    aceptados = [c for c in casos if c["aceptado"]]

    # Tiempos por fase (reloj real).
    fases = {f: _estadistica([r["tiempos_s"][f] for r in procesados if f in r["tiempos_s"]]) for f in FASES}
    totales = _estadistica([r["tiempos_s"]["total"] for r in procesados])
    t_rev = [r["tiempos_s"]["total"] for r in revisiones]
    t_rev_docs = [sum(r["tiempos_s"].get(t, 0.0) for t in TIPOS_DOCUMENTO) for r in revisiones]

    # Documentos y almacenamiento.
    pdfs: list[Path] = []
    texs: list[Path] = []
    fallidas: list[str] = []
    por_tipo: dict[str, dict[str, int]] = {t: {"n": 0, "bytes_pdf": 0, "paginas": 0} for t in TIPOS_DOCUMENTO}
    t_docs_pdf: list[float] = []
    hay_xelatex = documentos.encontrar_xelatex() is not None
    for r in procesados + revisiones:
        for tipo, d in r["documentos"].items():
            if d.get("tex") is None:
                continue
            texs.append(Path(d["tex"]))
            if d.get("pdf"):
                pdfs.append(Path(d["pdf"]))
                por_tipo[tipo]["n"] += 1
                por_tipo[tipo]["bytes_pdf"] += Path(d["pdf"]).stat().st_size
                t_docs_pdf.append(r["tiempos_s"].get(tipo, 0.0))
            elif k["compilar"] and hay_xelatex:
                fallidas.append(_ruta_registro(d["tex"], dir_salida))
    resumenes_docs: list[Mapping[str, Any] | None] = []
    for c in aceptados:
        for fuente in (c["documentos"], (c["revision"] or {}).get("documentos") or {}):
            for tipo, d in fuente.items():
                resumenes_docs.append(d)
                if d and d.get("paginas"):
                    por_tipo[tipo]["paginas"] += d["paginas"]
    sin_texto = _faltan_textos(resumenes_docs) if k["compilar"] and hay_xelatex else []
    base_bytes = Path(k["salidas"]["base"]).stat().st_size

    # Distribuciones.
    por_categoria_evaluador = Counter(c["categoria_evaluador"] for c in aceptados)
    por_categoria_final = Counter(c["categoria_final"] for c in aceptados)
    alertas = Counter(codigo for c in aceptados for codigo in c["alertas"])
    fichas_con = Counter(codigo for c in aceptados for codigo in set(c["alertas"]))
    severidad_de = {a.codigo: a.severidad for r in procesados if r["aceptado"] for a in r["resultado"].alertas}

    # Verificación contra los valores calculados a mano.
    esperados_casos = plan.get("casos", {})
    verif_casos = []
    for r in procesados:
        if r["caso"] in esperados_casos:
            dif = _diferencias_caso(r, esperados_casos[r["caso"]])
            verif_casos.append({"caso": r["caso"], "coincide": not dif, "diferencias": dif})
    verif_rev = []
    for r in revisiones:
        esperado = r["plan"].get("esperado")
        if esperado is not None:
            dif = _diferencias_revision(r, esperado)
            verif_rev.append({"caso": r["caso"], "coincide": not dif, "diferencias": dif})
    sin_esperado = [r["caso"] for r in procesados if esperados_casos and r["caso"] not in esperados_casos]

    cola = []
    caso_de_ficha = {c.get("ficha_id"): c["caso"] for c in aceptados}
    for f in k["cola"]:
        cola.append(
            {
                "caso": caso_de_ficha.get(f["ficha_id"], ""),
                "ficha_id": f["ficha_id"],
                "edificacion_id": f["edificacion_id"],
                "municipio": f["municipio"],
                "categoria": f["categoria"],
                "prioridad": f["prioridad"],
                "motivos": f["motivos"],
                "aviso_provisional": f["aviso_provisional"],
                "calculado_en": f["calculado_en"],
                "vence_en": f["vence_en"],
                "horas_restantes": f["horas_restantes"],
                "vencida": f["vencida"],
            }
        )

    reinspecciones = {
        edificacion: [
            {
                "inspeccion_id": e["inspeccion_id"],
                "fecha": e["fecha"],
                "nivel_replicas": e["nivel_replicas"],
                "r_min": e["r_min"],
                "categoria": e["categoria"],
                "estado": e["estado"],
            }
            for e in entradas
        ]
        for edificacion, entradas in k["historiales"].items()
    }

    n_pdf = len(pdfs)
    n_casos = max(len(aceptados), 1)
    # Por caso aceptado, con su revisión de segundo nivel cuando la hubo.
    t_proceso_medio = (sum(r["tiempos_s"]["total"] for r in procesados if r["aceptado"]) + sum(t_rev)) / n_casos
    t_sin_docs = sum(fases[f]["media"] for f in ("captura", "replicas", "motor", "plataforma"))
    bytes_docs_caso = sum(p.stat().st_size for p in pdfs + texs) / n_casos
    reporte: dict[str, Any] = {
        "titulo": "Campaña de laboratorio pre-CaRe v0-lab",
        "aviso": AVISO_LABORATORIO,
        "generado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inicio_real": k["inicio_real"].isoformat(timespec="seconds"),
        "reloj": {
            "tipo": "simulado",
            "descripcion": (
                "Cada ficha se calcula con el instante de recepción del envío en ODK Central (__system.submissionDate, "
                "hora de Colombia) y cada revisión con su propio instante; la cola de revisión y el tablero se evalúan "
                "en el instante de corte. Los tiempos de operación son de reloj real."
            ),
            "corte": k["corte"],
        },
        "entorno": {
            "python": sys.version.split()[0],
            "sistema": f"{_sistema.system()} {_sistema.release()}",
            "precare": __version__,
            "protocolo": VERSION_PROTOCOLO,
            "tablas": tablas.version,
            "estado_tablas": tablas.estado,
            "version_calibracion_id": k["version_id"],
            "xelatex": documentos.encontrar_xelatex(),
            "pdftotext": documentos.encontrar_pdftotext(),
            "git": _git_revision(),
            "casos": Path(k["dir_casos"]).resolve().as_posix(),
            "esperados": bool(plan),
        },
        "compilacion": {
            "pdf": bool(k["compilar"]) and hay_xelatex,
            "fallidas": fallidas,
            "sin_texto": sin_texto,
            "segundos_por_pdf": round(sum(t_docs_pdf) / len(t_docs_pdf), 4) if t_docs_pdf else None,
        },
        "casos": casos,
        "resumen": {
            "envios": len(casos),
            "aceptados": len(aceptados),
            "rechazados": len(casos) - len(aceptados),
            "edificaciones": len({c["edificacion_id"] for c in aceptados}),
            "por_categoria_evaluador": {c: por_categoria_evaluador.get(c, 0) for c in CATEGORIAS},
            "por_categoria_final": {c: por_categoria_final.get(c, 0) for c in CATEGORIAS},
            "por_causa": dict(sorted(Counter(c["causa"] for c in aceptados).items())),
            "por_banda": dict(sorted(Counter(c["banda"] for c in aceptados).items())),
            "por_nivel_replicas": dict(sorted(Counter(c["nivel_replicas"] for c in aceptados).items())),
            "por_prioridad_final": {p: sum(1 for c in aceptados if c["prioridad_final"] == p) for p in PRIORIDADES},
            "requieren_segundo_nivel": sum(1 for c in aceptados if c["requiere_segundo_nivel"]),
            "con_aviso_provisional": sum(1 for c in aceptados if c["aviso_provisional"]),
            "plataforma": k["resumen_plataforma"],
        },
        "alertas": {
            "por_codigo": {
                codigo: {"n": n, "fichas": fichas_con[codigo], "severidad": severidad_de.get(codigo, "")}
                for codigo, n in sorted(alertas.items())
            },
            "por_severidad": {
                s: sum(c["alertas_por_severidad"][s] for c in aceptados) for s in SEVERIDADES_ALERTA
            },
        },
        "revisiones": {
            "aplicadas": [
                {
                    "caso": r["caso"],
                    "revisor_id": r["registro"]["revisor_id"],
                    "fecha": r["registro"]["fecha"],
                    "categoria_evaluador": r["registro"]["categoria_evaluador"],
                    "categoria_revisor": r["registro"]["categoria_revisor"],
                    "categoria_final": r["registro"]["categoria_final"],
                    "discrepancia": r["registro"]["discrepancia"],
                    "dentro_de_plazo": r["registro"]["dentro_de_plazo"],
                    "prioridad_final": r["resultado"].prioridad,
                    "causa_final": r["resultado"].causa,
                    "firma_revisor": bool(r["registro"].get("firma_revisor", False)),
                    "revisor_matricula": r["registro"].get("revisor_matricula"),
                    "alertas_resueltas": len(r["registro"].get("alertas") or []),
                    "horas_desde_calculo": round(
                        revision.transcurrido(r["resultado"].calculado_en, r["registro"]["fecha"]).total_seconds() / 3600.0, 2
                    ),
                }
                for r in revisiones
            ],
            "errores": list(k["errores_revision"]),
            "tiempo_total_s": round(sum(t_rev), 6),
        },
        "cola_revision": cola,
        "reinspecciones": reinspecciones,
        "verificacion": {
            "casos": {
                "total": len(verif_casos),
                "coinciden": sum(1 for v in verif_casos if v["coincide"]),
                "detalle": verif_casos,
                "sin_valor_esperado": sin_esperado,
            },
            "revisiones": {
                "total": len(verif_rev),
                "coinciden": sum(1 for v in verif_rev if v["coincide"]),
                "detalle": verif_rev,
            },
        },
        "tiempos": {
            "unidad": "segundos (reloj real)",
            "fases": fases,
            "por_caso_total": totales,
            "revisiones": {
                "n": len(revisiones),
                **_estadistica(t_rev),
                "documentos_total": round(sum(t_rev_docs), 6),
            },
            **k["tiempos_generales"],
        },
        "almacenamiento": {
            "base_bytes": base_bytes,
            "registros_por_tabla": k["conteo_tablas"],
            "evidencias_sin_huella": k["evidencias_sin_huella"],
            "documentos": {
                "pdf": {"n": n_pdf, "bytes": sum(p.stat().st_size for p in pdfs)},
                "tex": {"n": len(texs), "bytes": sum(p.stat().st_size for p in texs)},
                "por_tipo": por_tipo,
            },
            "csv_bytes": sum(Path(p).stat().st_size for p in k["salidas"]["csv"]),
            "geojson_bytes": Path(k["salidas"]["geojson"]).stat().st_size,
            "tablero_bytes": Path(k["salidas"]["tablero"]).stat().st_size,
        },
        "integridad": {
            "huellas_distintas": len(k["huellas"]),
            "claves_foraneas_rotas": k["claves_foraneas"],
            "integrity_check": k["integridad"],
        },
        "fall_n": k["comparacion_falln"],
        "proyeccion": {
            "descripcion": (
                "Extrapolación lineal de los tiempos y tamaños medidos en esta campaña (por caso aceptado, con su "
                "revisión de segundo nivel cuando la hubo), en un solo proceso; no es una estimación de operación en campo."
            ),
            "segundos_por_caso": round(t_proceso_medio, 4),
            "segundos_por_caso_sin_documentos": round(t_sin_docs, 6),
            "kib_base_por_caso": round(base_bytes / 1024.0 / n_casos, 2),
            "kib_documentos_por_caso": round(bytes_docs_caso / 1024.0, 2),
            "escenarios": [
                {
                    "inspecciones": n,
                    "horas_proceso_serial": round(n * t_proceso_medio / 3600.0, 3),
                    "minutos_sin_documentos": round(n * t_sin_docs / 60.0, 3),
                    "mib_base": round(n * base_bytes / n_casos / 1024.0 / 1024.0, 2),
                    "mib_documentos": round(n * bytes_docs_caso / 1024.0 / 1024.0, 1),
                }
                for n in (100, 1000, 10000)
            ],
        },
        "salidas": {
            "base": _ruta_registro(k["salidas"]["base"], dir_salida),
            "csv": [_ruta_registro(p, dir_salida) for p in k["salidas"]["csv"]],
            "geojson": _ruta_registro(k["salidas"]["geojson"], dir_salida),
            "tablero": _ruta_registro(k["salidas"]["tablero"], dir_salida),
            "documentos": _ruta_registro(k["salidas"]["documentos"], dir_salida),
            "reporte_json": "reporte_laboratorio.json",
            "reporte_md": "reporte_laboratorio.md",
        },
    }
    reporte["cuestiones_operativas"] = _cuestiones_operativas(reporte)
    return reporte


def _num(x: float | int | None, decimales: int = 3) -> str:
    """Número con coma decimal (``—`` si falta)."""
    if x is None:
        return "—"
    return f"{x:.{decimales}f}".replace(".", ",")


def _cuenta(n: int, singular: str, plural: str) -> str:
    """«1 ficha», «3 fichas»."""
    return f"{n} {singular if n == 1 else plural}"


def _celda(texto: Any) -> str:
    return str(texto).replace("|", "\\|").replace("\n", " ")


def _tabla_md(encabezados: list[str], filas: list[list[Any]]) -> list[str]:
    lineas = ["| " + " | ".join(encabezados) + " |", "|" + "|".join("---" for _ in encabezados) + "|"]
    lineas += ["| " + " | ".join(_celda(c) for c in fila) + " |" for fila in filas]
    return lineas


def reporte_markdown(rep: Mapping[str, Any]) -> str:
    """Reporte de la campaña en Markdown (español), a partir del diccionario de ``campana_laboratorio``."""
    L: list[str] = []
    res = rep["resumen"]
    ent = rep["entorno"]
    L += [
        f"# {rep['titulo']}",
        "",
        f"> {rep['aviso']}",
        "",
        "Reporte generado automáticamente por `precare.pipeline.campana_laboratorio` "
        f"(precare {ent['precare']}, protocolo {ent['protocolo']}, tablas {ent['tablas']} en estado «{ent['estado_tablas']}»).",
        "Es una prueba de integración de los componentes en un entorno controlado, con casos ficticios diseñados "
        "en el laboratorio: no hay datos de campo ni edificaciones reales, y ninguna categoría de este reporte sirve "
        "para decidir la ocupación de una edificación.",
        "",
        "## 1. Qué se probó",
        "",
        "Cada envío del formulario `care_v0lab` (JSON con la estructura de la API OData de ODK Central) recorrió la "
        "cadena completa: captura y validación → nivel de réplicas de la zona en la fecha de la inspección "
        "(Reasenberg y Jones o nivel manual) → índice R por piso y dirección, regla de decisión y controles de "
        "coherencia → registro en la plataforma SQLite (evento, actividad de réplicas, versión de tablas, inspección, "
        "elementos, evidencias y ficha) → ficha técnica, informe para los ocupantes y aviso provisional en PDF → "
        "revisión de segundo nivel → exportación CSV y GeoJSON → tablero territorial.",
        "",
        "## 2. Entorno y reloj",
        "",
    ]
    L += _tabla_md(
        ["Elemento", "Valor"],
        [
            ["Ejecución (UTC)", rep["inicio_real"]],
            ["Python", ent["python"]],
            ["Sistema", ent["sistema"]],
            ["Revisión del árbol (git)", ent["git"] or "no disponible"],
            ["XeLaTeX", ent["xelatex"] or "no disponible (sin PDF)"],
            ["pdftotext", ent["pdftotext"] or "no disponible"],
            ["Casos", ent["casos"]],
            ["Reloj", f"{rep['reloj']['tipo']}; corte {rep['reloj']['corte']}"],
        ],
    )
    L += ["", rep["reloj"]["descripcion"], ""]

    L += ["## 3. Resultados por caso", ""]
    filas = []
    for c in rep["casos"]:
        if not c["aceptado"]:
            filas.append([c["caso"], "rechazado", "—", "—", "—", "—", "—", "—", "—", f"{len(c['errores'])} errores", _num(c["tiempos_s"]["total"], 3)])
            continue
        r_txt = "sin R" if c["r_min"] is None else f"{_num(c['r_min'], 4)} (P{c['piso_critico']}-{c['direccion_critica']})"
        rev = c["revision"]
        final = f"{c['categoria_evaluador']} → {c['categoria_final']}" if rev else c["categoria_final"]
        sev = c["alertas_por_severidad"]
        filas.append(
            [
                c["caso"],
                f"{c['municipio']} ({c['municipio_divipola']})",
                c["fecha"],
                f"{c['zona'] or 'sin zona'}: {c['nivel_replicas']}",
                r_txt,
                c["banda"],
                final,
                c["causa"],
                c["prioridad_final"],
                f"{sev['bloqueante']}/{sev['advertencia']}/{sev['informativa']}",
                _num(c["tiempos_s"]["total"], 3),
            ]
        )
    L += _tabla_md(
        ["Caso", "Municipio", "Fecha", "Zona: nivel", "R mín. (piso-dir.)", "Banda", "Categoría", "Causa", "Prioridad", "Alertas b/a/i", "Tiempo (s)"],
        filas,
    )
    L += [
        "",
        "Categoría «X → Y»: X la del evaluador (motor) e Y la final tras la revisión de segundo nivel. Alertas: "
        "bloqueantes/advertencias/informativas.",
        "",
    ]
    rechazados = [c for c in rep["casos"] if not c["aceptado"]]
    for c in rechazados:
        L += [f"Envío rechazado `{c['archivo']}`:", ""] + [f"- {e}" for e in c["errores"]] + [""]

    L += ["## 4. Distribución de categorías", ""]
    L += _tabla_md(
        ["Categoría", "Nombre", "Evaluador (motor)", "Final (tras revisión)"],
        [[cat, NOMBRE_CATEGORIA[cat], res["por_categoria_evaluador"][cat], res["por_categoria_final"][cat]] for cat in CATEGORIAS],
    )
    L += [
        "",
        f"Envíos: {res['envios']} ({_cuenta(res['aceptados'], 'aceptado', 'aceptados')}, "
        f"{_cuenta(res['rechazados'], 'rechazado', 'rechazados')}); edificaciones: "
        f"{res['edificaciones']}. Causas: "
        + ", ".join(f"{k} {v}" for k, v in res["por_causa"].items())
        + ". Bandas: "
        + ", ".join(f"{k} {v}" for k, v in res["por_banda"].items())
        + ". Niveles de réplicas: "
        + ", ".join(f"{k} {v}" for k, v in res["por_nivel_replicas"].items())
        + f". Requieren revisión de segundo nivel: {res['requieren_segundo_nivel']}; con aviso provisional: "
        f"{res['con_aviso_provisional']}.",
        "",
        "## 5. Alertas de coherencia",
        "",
    ]
    L += _tabla_md(
        ["Código", "Severidad", "Alertas", "Fichas"],
        [[codigo, d["severidad"], d["n"], d.get("fichas", "—")] for codigo, d in rep["alertas"]["por_codigo"].items()],
    )
    L += ["", "«Alertas» cuenta cada alerta (una ficha puede tener varias del mismo código); «Fichas», las fichas que la tienen."]
    ps = rep["alertas"]["por_severidad"]
    L += ["", f"Total por severidad: bloqueantes {ps['bloqueante']}, advertencias {ps['advertencia']}, informativas {ps['informativa']}.", ""]

    L += ["## 6. Revisión de segundo nivel", ""]
    L += _tabla_md(
        ["Caso", "Revisor", "Fecha", "Horas", "Cat. evaluador", "Cat. revisor", "Cat. final", "Causa final", "Discrepancia",
         "En plazo", "Prioridad final", "Alertas resueltas", "Firma el revisor"],
        [
            [
                r["caso"], r["revisor_id"], r["fecha"], _num(r["horas_desde_calculo"], 1), r["categoria_evaluador"],
                r["categoria_revisor"], r["categoria_final"], r.get("causa_final", "—"), "sí" if r["discrepancia"] else "no",
                "sí" if r["dentro_de_plazo"] else "no", r["prioridad_final"], r.get("alertas_resueltas", "—"),
                "sí" if r.get("firma_revisor") else "no",
            ]
            for r in rep["revisiones"]["aplicadas"]
        ],
    )
    L += ["", f"Cola de revisión al corte ({rep['reloj']['corte']}):", ""]
    if rep["cola_revision"]:
        L += _tabla_md(
            ["Orden", "Caso", "Municipio", "Categoría", "Prioridad", "Motivos", "Aviso provisional", "Vence", "Horas restantes", "Vencida"],
            [
                [
                    i, f["caso"], f["municipio"], f["categoria"], f["prioridad"], "; ".join(f["motivos"]),
                    "sí" if f["aviso_provisional"] else "no", f["vence_en"], _num(f["horas_restantes"], 1),
                    "sí" if f["vencida"] else "no",
                ]
                for i, f in enumerate(rep["cola_revision"], start=1)
            ],
        )
    else:
        L += ["Sin fichas pendientes."]
    L += [""]

    v = rep["verificacion"]
    L += ["## 7. Verificación contra los valores calculados a mano", ""]
    if v["casos"]["total"]:
        L += [
            f"Casos: {v['casos']['coinciden']} de {v['casos']['total']} coinciden con `esperados.json` (todas sus "
            "claves de resultado: identificadores, fecha y reloj del cálculo, R por piso y dirección con sus elementos y "
            "su ΣQ, banda, nivel de réplicas, categorías, causa, prioridad, alertas, estado, aviso, medida y firma; una "
            "clave desconocida cuenta como diferencia). Revisiones: "
            f"{v['revisiones']['coinciden']} de {v['revisiones']['total']} (categoría y causa finales, discrepancia, "
            "plazo, prioridad, estado y firma).",
            "",
        ]
        for d in v["casos"]["detalle"] + v["revisiones"]["detalle"]:
            if not d["coincide"]:
                L += [f"- {d['caso']}: " + "; ".join(d["diferencias"])]
        if v["casos"]["sin_valor_esperado"]:
            L += [f"- Casos sin valor esperado: {', '.join(v['casos']['sin_valor_esperado'])}"]
    else:
        L += ["No se encontró `esperados.json`: la campaña no se comparó con valores calculados a mano."]
    L += [""]

    t = rep["tiempos"]
    L += ["## 8. Tiempos de operación (reloj real)", ""]
    L += _tabla_md(
        ["Fase", "Casos", "Total (s)", "Media (s)", "Mínimo (s)", "Máximo (s)"],
        [[f, d["n"], _num(d["total"], 4), _num(d["media"], 4), _num(d["minimo"], 4), _num(d["maximo"], 4)] for f, d in t["fases"].items()],
    )
    pc = t["por_caso_total"]
    L += [
        "",
        f"Por caso (de la captura a los documentos): media {_num(pc['media'], 3)} s, mínimo {_num(pc['minimo'], 3)} s, "
        f"máximo {_num(pc['maximo'], 3)} s, total {_num(pc['total'], 2)} s. Revisiones ({t['revisiones']['n']}): total "
        f"{_num(t['revisiones']['total'], 2)} s (documentos {_num(t['revisiones']['documentos_total'], 2)} s). Registro "
        f"inicial {_num(t['registro_inicial'], 4)} s; exportación CSV y GeoJSON {_num(t['exportacion_csv_geojson'], 4)} s; "
        f"tablero {_num(t['tablero'], 4)} s. Campaña completa: {_num(t.get('campana_s'), 2)} s.",
        "",
    ]
    if rep["compilacion"]["segundos_por_pdf"] is not None:
        L += [f"Compilación: {_num(rep['compilacion']['segundos_por_pdf'], 2)} s por PDF en promedio (XeLaTeX, una pasada).", ""]

    a = rep["almacenamiento"]
    L += ["## 9. Almacenamiento", ""]
    L += _tabla_md(
        ["Salida", "Tamaño"],
        [
            ["Base SQLite", f"{_num(a['base_bytes'] / 1024.0, 1)} KiB"],
            ["PDF", f"{a['documentos']['pdf']['n']} archivos, {_num(a['documentos']['pdf']['bytes'] / 1024.0, 1)} KiB"],
            ["Fuentes .tex", f"{a['documentos']['tex']['n']} archivos, {_num(a['documentos']['tex']['bytes'] / 1024.0, 1)} KiB"],
            ["Exportación CSV", f"{_num(a['csv_bytes'] / 1024.0, 1)} KiB"],
            ["GeoJSON", f"{_num(a['geojson_bytes'] / 1024.0, 1)} KiB"],
            ["Tablero HTML", f"{_num(a['tablero_bytes'] / 1024.0, 1)} KiB"],
        ],
    )
    L += ["", "Documentos por tipo:", ""]
    L += _tabla_md(
        ["Tipo", "PDF", "KiB", "Páginas"],
        [[tipo, d["n"], _num(d["bytes_pdf"] / 1024.0, 1), d["paginas"] or "—"] for tipo, d in a["documentos"]["por_tipo"].items()],
    )
    L += ["", "Registros por tabla de la plataforma:", ""]
    L += _tabla_md(["Tabla", "Registros"], [[tabla, n] for tabla, n in a["registros_por_tabla"].items()])
    i = rep["integridad"]
    L += [
        "",
        "## 10. Integridad y trazabilidad",
        "",
        f"Huellas SHA-256 de los registros que no coinciden: {i['huellas_distintas']}. Claves foráneas rotas: "
        f"{i['claves_foraneas_rotas']}. `PRAGMA integrity_check`: {i['integrity_check']}. Cada ficha registra la "
        "versión del protocolo, la de las tablas, la huella de la inspección de entrada, la actividad de réplicas "
        "vigente en su zona y la versión de calibración.",
        "",
    ]

    f = rep["fall_n"]
    L += ["## 11. Enlace con el motor fall_n: R con las tablas eta derivadas", ""]
    if f["tablas"]:
        L += [
            "Las tablas eta de columna dúctil derivadas de corridas del motor multiescala fall_n "
            "(`care/tablas/derivadas`) reemplazan la fila de columna dúctil de la JBDPA; aquí se recalcula, en "
            "memoria, R y la categoría de los casos con columnas dúctiles. Son supuestos de laboratorio (clases por "
            "ductilidad) y no se usan en las fichas de la campaña.",
            "",
        ]
        L += _tabla_md(
            ["Tabla", "η 0", "η I", "η II", "η III", "η IV", "η V"],
            [[n] + [_num(e[c], 3) for c in ("0", "I", "II", "III", "IV", "V")] for n, e in f["eta_columna_ductil"].items()],
        )
        L += [""]
        enc = ["Caso", "v0-lab (R, cat.)"] + [f"{n} (R, cat.)" for n in f["tablas"]]
        filas = []
        for fila in f["casos"]:
            celdas = [fila["caso"], f"{_num(fila['v0-lab']['r_min'], 4)}, {fila['v0-lab']['categoria']}"]
            for n in f["tablas"]:
                celdas.append(f"{_num(fila[n]['r_min'], 4)}, {fila[n]['categoria']}")
            filas.append(celdas)
        L += _tabla_md(enc, filas)
        L += [""]
        for n in f["tablas"]:
            cambian = [c["caso"] for c in f["casos"] if c[n]["categoria"] != c["v0-lab"]["categoria"]]
            L += [
                f"- Con `{n}` cambia la categoría de {len(cambian)} de {len(f['casos'])} casos"
                + (f" ({', '.join(cambian)})" if cambian else "")
                + ": la tabla eta de columna dúctil pesa en la decisión y debe calibrarse en el proyecto antes de usarse."
            ]
        if f.get("sinteticos"):
            nombres = ["v0-lab"] + list(f["tablas"])
            L += [
                "",
                "Edificaciones sintéticas (vivienda de un piso con 4 columnas dúctiles por dirección, todas en la misma "
                "clase): R, banda y categoría con nivel de réplicas bajo/medio/alto; «rfr» marca la advertencia "
                "r_fuera_de_rango y «inc» la bloqueante clase_incompatible_categoria (con nivel medio).",
                "",
            ]
            filas_s = []
            for s in f["sinteticos"]:
                celdas = [f"todas en clase {s['clase']}"]
                for n in nombres:
                    d = s[n]
                    marcas = {"r_fuera_de_rango": "rfr", "clase_incompatible_categoria": "inc"}
                    extra = "".join(f" +{marcas[a]}" for a in d["alertas"])
                    cats = "/".join(d["categorias"][nv] for nv in ("bajo", "medio", "alto"))
                    celdas.append(f"{_num(d['r_min'], 3)} {d['banda']} {cats}{extra}")
                filas_s.append(celdas)
            L += _tabla_md(["Edificación"] + nombres, filas_s)
            L += [
                "",
                "Las tablas derivadas fijan η_V = 0, como la JBDPA: con todas las columnas en clase V, R = 0 y la "
                "categoría es D. Un R de 0,80 o más con la mitad de Q en clase III o más dispara r_fuera_de_rango: una "
                "tabla derivada con η_III alto no es coherente con los umbrales de coherencia de v0-lab, y tabla y "
                "umbrales deben calibrarse juntos (las notas de cada tabla derivada registran si los cumple).",
            ]
    else:
        L += ["No se encontraron tablas derivadas de fall_n en `care/tablas/derivadas`."]
    if f.get("retirados"):
        L += ["", "Especímenes sin tabla derivada (sin δu admisible; `calibracion.RETIRADOS`):", ""]
        L += [f"- `{clave}`: {motivo}" for clave, motivo in f["retirados"].items()]
    L += [""]

    p = rep["proyeccion"]
    L += ["## 12. Potencial de ampliación (extrapolación de laboratorio)", "", p["descripcion"], ""]
    L += _tabla_md(
        ["Inspecciones", "Horas de proceso en serie", "Minutos sin documentos", "Base (MiB)", "Documentos (MiB)"],
        [
            [e["inspecciones"], _num(e["horas_proceso_serial"], 2), _num(e["minutos_sin_documentos"], 2), _num(e["mib_base"], 2), _num(e["mib_documentos"], 1)]
            for e in p["escenarios"]
        ],
    )
    L += ["", "## 13. Cuestiones operativas observadas", ""]
    L += [f"- {n}" for n in rep["cuestiones_operativas"]]
    L += ["", "## 14. Salidas", ""]
    s = rep["salidas"]
    L += [
        f"- Base de la plataforma: `{s['base']}`",
        f"- Exportación CSV (una tabla por archivo): `exportacion_csv/` ({len(s['csv'])} archivos y `LEEME.txt`)",
        f"- GeoJSON (RFC 7946, una entidad por edificación con su última ficha): `{s['geojson']}`",
        f"- Tablero territorial autocontenido: `{s['tablero']}`",
        f"- Fichas, informes y avisos (PDF y .tex): `{s['documentos']}/<caso>/`; tras la revisión, en `<caso>/revisada/`",
        f"- Este reporte: `{s['reporte_md']}` y `{s['reporte_json']}`",
        "",
        "## 15. Límites",
        "",
        "- Prototipo de laboratorio (TRL 4): casos ficticios en un entorno controlado; no hay validación en campo.",
        "- Tablas v0-lab de la literatura (JBDPA) y parámetros genéricos de réplicas de California (Reasenberg y "
        "Jones 1989): no están calibrados para Colombia.",
        "- Sin servidor ODK Central real: los envíos son archivos JSON con su estructura y las fotos no se descargan.",
        "- Sin módulo de inteligencia artificial y sin modelo de movimiento del terreno.",
        "- Regla con réplicas simplificada: la fragilidad entra por la banda de R (sin curvas de fragilidad), la "
        "amenaza de réplicas por el nivel de la zona y la amenaza sísmica de fondo de la NSR-10 solo como la columna "
        "«bajo» de la matriz, que es el piso de la regla; no hay un cálculo explícito de la amenaza de fondo.",
        "- Los nudos se registran pero no entran en R (peso 0, como en la JBDPA, que suma solo elementos verticales); "
        "el DT cuenta los nudos entre los elementos que cargan en los pórticos: es una desviación declarada de v0-lab, "
        "que solo alerta con nudos de clase IV o V.",
        "- Bordes de las bandas: un R igual a un umbral va a la banda superior (R ≥ 0,95 es «leve»); la JBDPA usa "
        "desigualdades estrictas. La ficha avisa cuando R cae justo en un umbral.",
        "- Las alertas informativas no llevan la ficha a revisión de segundo nivel (convención de laboratorio pendiente "
        "de decisión del equipo; el DT dice «toda ficha con alertas»); la ficha deja escrita su justificación.",
        "- El formulario no tiene un campo para las zonas o elementos restringidos de una ficha B: el informe no remite "
        "a indicaciones que no existen.",
        "- La decisión final sobre la ocupación la toma la autoridad competente.",
        "",
    ]
    return "\n".join(L)


__all__ = [
    "DIRECTORIO_CASOS",
    "DIRECTORIO_EVIDENCIA",
    "MARCADOR_CAMPANA",
    "NOMBRE_BASE",
    "NOMBRE_ESPERADOS",
    "ErrorNivel",
    "ErrorSalida",
    "aplicar_revision",
    "asegurar_evento",
    "campana_laboratorio",
    "instante_envio",
    "nivel_para_inspeccion",
    "procesar_envio",
    "registrar_actividad",
    "reporte_markdown",
    "resultado_desde_dict",
    "tablas_de_ficha",
    "tablas_de_version",
    "zonas_de_tablas",
]
