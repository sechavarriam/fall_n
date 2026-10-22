# SPDX-License-Identifier: GPL-3.0-or-later
"""Plataforma de datos del prototipo pre-CaRe (SQLite; versión de laboratorio v0-lab).

Guarda en una base SQLite de un solo archivo el modelo de datos simplificado del
documento técnico (DT v1.3, Figura 6): evento sísmico, actividad de réplicas,
versión de calibración, evaluador, edificación, inspección, ficha de decisión,
decisión de la autoridad, medición o ensayo, elemento evaluado, evidencia y
seguimiento, más la revisión de segundo nivel y los documentos generados (ficha,
informe para los ocupantes y aviso provisional). Es la unidad de laboratorio que
precede a la plataforma del proyecto (PostgreSQL y PostGIS) y solo guarda casos
de prueba en entorno controlado.

Reglas del esquema:

- Claves foráneas activas en cada conexión abierta con :func:`abrir`
  (``PRAGMA foreign_keys = ON``); ninguna relación borra en cascada, de modo que
  el historial de una edificación no se pierde.
- Cardinalidades de la Figura 6: inspección 1–1 ficha y ficha 1–0..1 decisión
  de la autoridad (``UNIQUE``); las demás son 1–N. La ficha cita siempre la
  versión de calibración y la actividad de réplicas vigente en su zona
  (``NULL`` si la zona no tenía una registrada y se usó el nivel por defecto).
  Las evidencias cuelgan de un elemento evaluado o, como admite la Figura 6,
  directamente de la inspección o de la edificación (reportes ciudadanos,
  formularios en papel digitalizados); claves foráneas compuestas impiden que
  una evidencia apunte a un elemento de otra inspección o de otra edificación.
- Procedencia en todos los registros: ``creado_en`` (UTC, ISO 8601),
  ``creado_por``, ``version_protocolo``, ``version_tablas`` (``NULL`` cuando no
  aplica, como en el evento sísmico) y ``huella``, el SHA-256 del JSON canónico
  de todas las columnas del registro salvo la propia huella;
  :func:`verificar_huellas` la recalcula y señala los registros cambiados por
  fuera de este módulo. Los registros que pueden cambiar después (evaluador,
  edificación, evidencia, ficha y decisión de la autoridad) guardan
  ``actualizado_en`` y, en ``cambios``, la lista de cambios posteriores (fecha,
  quién, motivo, valor anterior y valor nuevo).
- Sin datos personales de los ocupantes: el esquema no tiene campos para ellos,
  de la inspección solo se guardan los campos técnicos del modelo (nunca el
  envío crudo del formulario) y los textos libres pasan por
  :func:`depurar_texto`.
- Coordenadas en grados decimales MAGNA-SIRGAS (EPSG:4686), dentro de los
  límites de Colombia; el GeoJSON (RFC 7946) las escribe como [lon, lat] y las
  trata como WGS 84 (la diferencia es submétrica).

Flujo de registro: :func:`registrar_evento` → :func:`registrar_actividad_replicas`
→ :func:`registrar_version_calibracion` → :func:`registrar_evaluacion` (la ficha
tal como la calculó el motor, "en_revision" o "emitida") →
:func:`registrar_revision` con el registro de ``revision.aplicar_concepto``
(actualiza la ficha) → :func:`registrar_documento` →
:func:`registrar_entrega_informe` → :func:`registrar_decision_autoridad` →
:func:`registrar_seguimiento`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import AVISO_LABORATORIO, VERSION_PROTOCOLO
from .privacidad import MARCA_DATO_PERSONAL, depurar_texto
from .modelo import (
    CATEGORIAS,
    CLASES,
    CONDICIONES_PREVALENTES,
    DIRECCIONES,
    EPOCAS,
    NIVELES_NO_ESTRUCTURAL,
    NIVELES_REPLICAS,
    NOMBRE_CATEGORIA,
    PRIORIDADES,
    SEVERIDADES_ALERTA,
    SISTEMAS,
    TIPOS_ELEMENTO,
    USOS,
    USOS_ESENCIALES,
    Edificacion,
    Evaluador,
    Inspeccion,
    Resultado,
    mas_restrictiva,
)
from .tablas import BANDAS, TablasCalibracion

# ---------------------------------------------------------------------------
# Constantes y vocabularios de la plataforma
# ---------------------------------------------------------------------------

VERSION_ESQUEMA = 2
"""Versión del esquema, guardada en ``PRAGMA user_version``.

La 2 agrega la fuente del nivel en la actividad de réplicas (calculado o fijado por
el equipo), la causa «revision_segundo_nivel» y, en la revisión de segundo nivel,
la firma del revisor, la resolución de cada alerta y la ficha revisada."""

ENTIDADES_FIGURA_6: tuple[str, ...] = (
    "evento_sismico",
    "actividad_replicas",
    "version_calibracion",
    "evaluador",
    "edificacion",
    "inspeccion",
    "ficha_decision",
    "decision_autoridad",
    "medicion_ensayo",
    "elemento_evaluado",
    "evidencia",
    "seguimiento",
)
"""Las doce entidades del modelo de datos del DT (Figura 6)."""

TABLAS: tuple[str, ...] = (
    "evento_sismico",
    "actividad_replicas",
    "version_calibracion",
    "evaluador",
    "edificacion",
    "inspeccion",
    "elemento_evaluado",
    "evidencia",
    "ficha_decision",
    "revision_segundo_nivel",
    "documento",
    "decision_autoridad",
    "seguimiento",
    "medicion_ensayo",
)
"""Todas las tablas, en orden de dependencia (padres primero); así se exportan."""

COLUMNAS_PROCEDENCIA: tuple[str, ...] = ("creado_en", "creado_por", "version_protocolo", "version_tablas", "huella")
TABLAS_CON_CAMBIOS: tuple[str, ...] = ("evaluador", "edificacion", "evidencia", "ficha_decision", "decision_autoridad")

BANDAS_FICHA: tuple[str, ...] = BANDAS + ("sin_r",)
CAUSAS: tuple[str, ...] = ("R", "prevalente", "no_estructural", "margen_tipologia", "revision_segundo_nivel")
"""Las cuatro del motor y la de la revisión de segundo nivel (cuando el revisor sube la categoría)."""
CAUSA_REVISION = "revision_segundo_nivel"
FUENTES_ACTIVIDAD: tuple[str, ...] = ("rj", "manual", "equipo")
"""Fuente del nivel de réplicas: calculado con Reasenberg y Jones, manual de la tabla o fijado por el equipo."""
ESTADOS_FICHA: tuple[str, ...] = ("en_revision", "emitida")
ROLES: tuple[str, ...] = ("evaluador", "ingeniero", "revisor")
ROLES_REVISOR: tuple[str, ...] = ("revisor", "ingeniero")
"""Roles que pueden hacer la revisión de segundo nivel, siempre con matrícula."""
CATEGORIAS_PREVALENTES: tuple[str, ...] = ("C", "D")
CATEGORIAS_NO_ESTRUCTURAL: tuple[str, ...] = ("A", "B", "C")
"""El daño no estructural por sí solo nunca lleva a D."""

NIVELES_INSPECCION: dict[str, str] = {
    "rapida": "Evaluación rápida (visual)",
    "care": "Inspección por elemento con la herramienta CaRe (nivel intermedio, cuantitativo)",
    "detallada": "Evaluación detallada (visual)",
    "ingenieril": "Evaluación ingenieril (levantamientos, ensayos y análisis)",
}
TIPOS_MEDICION: dict[str, str] = {
    "vibracion_ambiental": "Vibración ambiental",
    "ensayo_no_destructivo": "Ensayo no destructivo",
    "ensayo_laboratorio": "Ensayo de laboratorio",
    "monitoreo": "Monitoreo",
}
TIPOS_INTERVENCION: dict[str, str] = {
    "medida_inmediata": "Medida inmediata (no estructural)",
    "apuntalamiento": "Apuntalamiento",
    "aislamiento": "Aislamiento del área o de la edificación",
    "reparacion": "Reparación",
    "refuerzo": "Refuerzo",
    "demolicion": "Demolición (decidida por la autoridad competente)",
}
ESTADOS_SEGUIMIENTO: tuple[str, ...] = ("pendiente", "en_curso", "ejecutada", "verificada", "cerrada")
ESTADOS_DECISION: tuple[str, ...] = ("vigente", "modificada", "levantada")
ESTADOS_VALIDACION: tuple[str, ...] = ("pendiente", "validada", "rechazada")
TIPOS_DOCUMENTO: dict[str, str] = {
    "ficha": "Ficha técnica",
    "informe": "Informe para los ocupantes",
    "aviso": "Aviso provisional",
}
MEDIOS_ENTREGA: dict[str, str] = {
    "impreso": "Impreso",
    "pdf": "PDF",
    "enlace": "Enlace por mensaje",
    "qr": "Código QR",
}
"""Medio de entrega del informe; nunca se guarda el contacto del ocupante."""

CRS_COORDENADAS = "EPSG:4686"
LIMITES_COLOMBIA: dict[str, tuple[float, float]] = {"lat": (-4.3, 16.0), "lon": (-82.0, -66.8)}
"""Caja que contiene el territorio colombiano, incluidas las islas (control de lat/lon invertidas)."""
PLAZO_REVISION_HORAS = 24.0
"""Plazo de la revisión de segundo nivel si la versión de calibración no lo fija."""


class ErrorPlataforma(ValueError):
    """Operación rechazada por la plataforma: dato incoherente, incompleto o duplicado."""


# Los datos personales de los textos libres los depura precare.privacidad.depurar_texto
# (se reexporta aquí como plataforma.depurar_texto).


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------


def _requerir(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise ErrorPlataforma(mensaje)


def _en_vocabulario(valor: Any, vocabulario: Iterable[str], campo: str) -> None:
    opciones = tuple(vocabulario)
    if valor not in opciones:
        raise ErrorPlataforma(f"Valor no válido para {campo}: {valor!r}; se espera uno de: {', '.join(opciones)}")


def _numero(valor: Any, campo: str, *, opcional: bool = False) -> float | None:
    if valor is None and opcional:
        return None
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        raise ErrorPlataforma(f"{campo} debe ser un número finito: {valor!r}")
    return float(valor)


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _instante(texto: str, *, fin_del_dia: bool = False) -> datetime:
    """Lee un instante ISO 8601; una fecha sola es la medianoche (o el final del día)."""
    t = str(texto).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        d = datetime.fromisoformat(t)
        return d + timedelta(hours=23, minutes=59, seconds=59) if fin_del_dia else d
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    return datetime.fromisoformat(t)


def _validar_fecha(texto: Any, campo: str) -> str:
    try:
        _instante(texto)
    except (TypeError, ValueError) as exc:
        raise ErrorPlataforma(f"Fecha no válida en {campo}: {texto!r} (se espera ISO 8601)") from exc
    return str(texto).strip()


def _horas_entre(inicio: datetime, fin: datetime) -> float:
    """Horas de ``inicio`` a ``fin``; si solo uno tiene zona horaria, el otro se lee en esa zona."""
    if inicio.tzinfo is None and fin.tzinfo is not None:
        inicio = inicio.replace(tzinfo=fin.tzinfo)
    elif fin.tzinfo is None and inicio.tzinfo is not None:
        fin = fin.replace(tzinfo=inicio.tzinfo)
    return (fin - inicio).total_seconds() / 3600.0


def _limpiar(obj: Any) -> Any:
    """Convierte a tipos JSON (dataclases, rutas, fechas, conjuntos) y cambia los no finitos por None."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _limpiar(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _limpiar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpiar(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_limpiar(v) for v in obj), key=str)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _a_json(obj: Any) -> str:
    """JSON canónico: claves ordenadas, UTF-8 sin escapar, sin espacios y sin NaN."""
    return json.dumps(_limpiar(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def sha256_archivo(ruta: Path | str) -> str:
    """SHA-256 del contenido de un archivo (huella de evidencias y documentos)."""
    h = hashlib.sha256()
    with Path(ruta).open("rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _validar_sha256(valor: str, campo: str) -> str:
    texto = str(valor).strip().lower()
    _requerir(re.fullmatch(r"[0-9a-f]{64}", texto) is not None, f"{campo} no es un SHA-256 en hexadecimal: {valor!r}")
    return texto


def _filas(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    cur = conn.execute(sql, tuple(params))
    nombres = [d[0] for d in cur.description]
    return [dict(zip(nombres, fila)) for fila in cur.fetchall()]


def _fila(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
    filas = _filas(conn, sql, params)
    return filas[0] if filas else None


def _verificar_conexion(conn: sqlite3.Connection) -> None:
    activas = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    _requerir(activas == 1, "La conexión no tiene activas las claves foráneas: ábrala con plataforma.abrir")


def _procedencia(creado_por: str = "", version_protocolo: str | None = None, version_tablas: str | None = None) -> dict[str, Any]:
    return {
        "creado_en": _ahora(),
        "creado_por": str(creado_por or ""),
        "version_protocolo": version_protocolo or VERSION_PROTOCOLO,
        "version_tablas": version_tablas,
    }


def _valor_sql(v: Any) -> Any:
    return int(v) if isinstance(v, bool) else v


def _igual(a: Any, b: Any) -> bool:
    numeros = (int, float)
    if isinstance(a, numeros) and isinstance(b, numeros) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def _huella_registro(fila: Mapping[str, Any]) -> str:
    """SHA-256 del JSON canónico de todas las columnas del registro salvo ``huella``."""
    return _sha256_texto(_a_json({k: v for k, v in fila.items() if k != "huella"}))


def _sellar(conn: sqlite3.Connection, tabla: str, clave: Any) -> None:
    fila = _fila(conn, f"SELECT * FROM {tabla} WHERE id = ?", (clave,))
    conn.execute(f"UPDATE {tabla} SET huella = ? WHERE id = ?", (_huella_registro(fila), clave))


def _insertar(conn: sqlite3.Connection, tabla: str, datos: Mapping[str, Any], prov: Mapping[str, Any]) -> Any:
    fila = {**{k: _valor_sql(v) for k, v in datos.items()}, **prov}
    columnas = ", ".join(fila)
    marcas = ", ".join("?" for _ in fila)
    cur = conn.execute(f"INSERT INTO {tabla} ({columnas}) VALUES ({marcas})", tuple(fila.values()))
    clave = fila["id"] if "id" in fila else cur.lastrowid
    _sellar(conn, tabla, clave)
    return clave


def _insertar_o_verificar(
    conn: sqlite3.Connection, tabla: str, clave: Mapping[str, Any], datos: Mapping[str, Any], prov: Mapping[str, Any]
) -> Any:
    """Inserta el registro o, si ya existe con la misma clave, comprueba que sea idéntico."""
    condicion = " AND ".join(f"{k} = ?" for k in clave)
    previa = _fila(conn, f"SELECT * FROM {tabla} WHERE {condicion}", tuple(clave.values()))
    if previa is not None:
        distintos = [k for k, v in datos.items() if not _igual(previa[k], _valor_sql(v))]
        _requerir(
            not distintos,
            f"Ya existe un registro de {tabla} con {dict(clave)} y otros datos ({', '.join(distintos)}); "
            "registre uno nuevo con otra clave en lugar de sobrescribirlo",
        )
        return previa["id"]
    return _insertar(conn, tabla, {**clave, **datos}, prov)


def _actualizar(
    conn: sqlite3.Connection, tabla: str, clave: Any, nuevos: Mapping[str, Any], *, por: str, motivo: str
) -> bool:
    """Actualiza campos de un registro, anota el cambio en ``cambios`` y renueva la huella."""
    fila = _fila(conn, f"SELECT * FROM {tabla} WHERE id = ?", (clave,))
    _requerir(fila is not None, f"No existe el registro {clave!r} en {tabla}")
    campos = {}
    for k, v in nuevos.items():
        v = _valor_sql(v)
        if not _igual(fila[k], v):
            campos[k] = [fila[k], v]
    if not campos:
        return False
    ahora = _ahora()
    historial = json.loads(fila["cambios"] or "[]")
    historial.append({"fecha": ahora, "por": str(por or ""), "motivo": motivo, "campos": campos})
    asignar = {k: nuevo for k, (_, nuevo) in campos.items()}
    asignar.update(actualizado_en=ahora, cambios=_a_json(historial))
    sets = ", ".join(f"{k} = ?" for k in asignar)
    conn.execute(f"UPDATE {tabla} SET {sets} WHERE id = ?", (*asignar.values(), clave))
    _sellar(conn, tabla, clave)
    return True


_COLUMNAS_JSON: dict[str, tuple[str, ...]] = {
    "actividad_replicas": ("parametros",),
    "version_calibracion": ("fuentes", "factores", "matriz_decision", "umbrales", "notas"),
    "evaluador": ("cambios",),
    "edificacion": ("geometria", "cambios"),
    "inspeccion": ("condiciones_prevalentes", "no_estructural"),
    "evidencia": ("metadatos", "cambios"),
    "ficha_decision": ("r_por_piso", "alertas", "explicacion", "resultado", "cambios"),
    "revision_segundo_nivel": ("alertas", "resultado"),
    "decision_autoridad": ("cambios",),
}
_COLUMNAS_BOOL = frozenset(
    {
        "estructural",
        "riesgo_caida",
        "requiere_segundo_nivel",
        "aviso_provisional",
        "informe_entregado",
        "discrepancia",
        "dentro_de_plazo",
        "remite_evaluacion_detallada",
        "firma_revisor",
    }
)


def _decodificar(tabla: str, fila: Mapping[str, Any]) -> dict[str, Any]:
    """Registro como diccionario, con las columnas JSON leídas y las banderas como bool."""
    d = dict(fila)
    for k in _COLUMNAS_JSON.get(tabla, ()):
        if isinstance(d.get(k), str):
            d[k] = json.loads(d[k])
    for k in _COLUMNAS_BOOL.intersection(d):
        if d[k] is not None:
            d[k] = bool(d[k])
    return d


# ---------------------------------------------------------------------------
# Esquema
# ---------------------------------------------------------------------------


def _en(valores: Iterable[str]) -> str:
    """Lista SQL de literales para las restricciones CHECK."""
    return "(" + ", ".join("'" + str(v).replace("'", "''") + "'" for v in valores) + ")"


_PROCEDENCIA_SQL = """
    creado_en TEXT NOT NULL,
    creado_por TEXT NOT NULL DEFAULT '',
    version_protocolo TEXT NOT NULL,
    version_tablas TEXT,
    huella TEXT NOT NULL DEFAULT ''"""

_CAMBIOS_SQL = """,
    actualizado_en TEXT,
    cambios TEXT NOT NULL DEFAULT '[]'"""


def _esquema_sql() -> str:
    cat = _en(CATEGORIAS)
    return f"""
CREATE TABLE IF NOT EXISTS evento_sismico (
    id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
    fecha TEXT NOT NULL,
    magnitud REAL NOT NULL CHECK (magnitud > 0 AND magnitud < 10),
    tipo_magnitud TEXT NOT NULL DEFAULT 'Mw',
    epicentro_lat REAL CHECK (epicentro_lat IS NULL OR epicentro_lat BETWEEN -90 AND 90),
    epicentro_lon REAL CHECK (epicentro_lon IS NULL OR epicentro_lon BETWEEN -180 AND 180),
    profundidad_km REAL CHECK (profundidad_km IS NULL OR profundidad_km >= 0),
    descripcion TEXT NOT NULL DEFAULT '',
    fuente TEXT NOT NULL DEFAULT '',{_PROCEDENCIA_SQL}
);

CREATE TABLE IF NOT EXISTS actividad_replicas (
    id INTEGER PRIMARY KEY,
    evento_id TEXT NOT NULL REFERENCES evento_sismico (id),
    zona_id TEXT NOT NULL CHECK (length(trim(zona_id)) > 0),
    nivel TEXT NOT NULL CHECK (nivel IN {_en(NIVELES_REPLICAS)}),
    parametros TEXT NOT NULL DEFAULT '{{}}',
    vigencia_desde TEXT NOT NULL,
    vigencia_hasta TEXT,
    fuente TEXT NOT NULL DEFAULT '' CHECK (fuente = '' OR fuente IN {_en(FUENTES_ACTIVIDAD)}),{_PROCEDENCIA_SQL},
    UNIQUE (evento_id, zona_id, vigencia_desde, fuente, nivel),
    CHECK (vigencia_hasta IS NULL OR substr(vigencia_hasta, 1, 10) >= substr(vigencia_desde, 1, 10))
);

CREATE TABLE IF NOT EXISTS version_calibracion (
    id INTEGER PRIMARY KEY,
    version TEXT NOT NULL UNIQUE CHECK (length(trim(version)) > 0),
    estado TEXT NOT NULL,
    fecha TEXT NOT NULL,
    aprobacion TEXT NOT NULL,
    fuentes TEXT NOT NULL DEFAULT '{{}}',
    factores TEXT NOT NULL,
    matriz_decision TEXT NOT NULL,
    umbrales TEXT NOT NULL,
    notas TEXT NOT NULL DEFAULT '[]',
    directorio TEXT NOT NULL DEFAULT '',
    huella_tablas TEXT NOT NULL CHECK (length(huella_tablas) = 64),{_PROCEDENCIA_SQL}
);

CREATE TABLE IF NOT EXISTS evaluador (
    id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
    nombre TEXT NOT NULL,
    rol TEXT NOT NULL CHECK (rol IN {_en(ROLES)}),
    matricula TEXT,
    formacion TEXT NOT NULL DEFAULT '',
    entidad TEXT NOT NULL DEFAULT '',{_PROCEDENCIA_SQL}{_CAMBIOS_SQL}
);

CREATE TABLE IF NOT EXISTS edificacion (
    id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
    nombre TEXT NOT NULL DEFAULT '',
    municipio_divipola TEXT NOT NULL
        CHECK (length(municipio_divipola) = 5 AND municipio_divipola NOT GLOB '*[^0-9]*'),
    municipio TEXT NOT NULL,
    departamento_divipola TEXT NOT NULL CHECK (departamento_divipola = substr(municipio_divipola, 1, 2)),
    departamento TEXT NOT NULL,
    uso TEXT NOT NULL CHECK (uso IN {_en(USOS)}),
    sistema TEXT NOT NULL CHECK (sistema IN {_en(SISTEMAS)}),
    taxonomia_gem TEXT NOT NULL,
    pisos INTEGER NOT NULL CHECK (pisos >= 1),
    epoca TEXT NOT NULL CHECK (epoca IN {_en(EPOCAS)}),
    lat REAL NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon REAL NOT NULL CHECK (lon BETWEEN -180 AND 180),
    geometria TEXT NOT NULL,
    crs TEXT NOT NULL DEFAULT '{CRS_COORDENADAS}',{_PROCEDENCIA_SQL}{_CAMBIOS_SQL}
);

CREATE TABLE IF NOT EXISTS inspeccion (
    id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
    edificacion_id TEXT NOT NULL REFERENCES edificacion (id),
    evento_id TEXT NOT NULL REFERENCES evento_sismico (id),
    fecha TEXT NOT NULL,
    nivel TEXT NOT NULL DEFAULT 'care' CHECK (nivel IN {_en(NIVELES_INSPECCION)}),
    zona_replicas TEXT NOT NULL DEFAULT '',
    condiciones_prevalentes TEXT NOT NULL DEFAULT '[]',
    no_estructural TEXT NOT NULL DEFAULT '{{}}',
    uso TEXT NOT NULL CHECK (uso IN {_en(USOS)}),
    sistema TEXT NOT NULL CHECK (sistema IN {_en(SISTEMAS)}),
    taxonomia_gem TEXT NOT NULL,
    pisos INTEGER NOT NULL CHECK (pisos >= 1),
    epoca TEXT NOT NULL CHECK (epoca IN {_en(EPOCAS)}),
    version_formulario TEXT NOT NULL DEFAULT '',
    origen TEXT NOT NULL DEFAULT '',
    observaciones TEXT NOT NULL DEFAULT '',
    huella_entrada TEXT NOT NULL CHECK (length(huella_entrada) = 64),{_PROCEDENCIA_SQL},
    UNIQUE (id, edificacion_id)
);

CREATE TABLE IF NOT EXISTS elemento_evaluado (
    id INTEGER PRIMARY KEY,
    inspeccion_id TEXT NOT NULL REFERENCES inspeccion (id),
    codigo TEXT NOT NULL CHECK (length(trim(codigo)) > 0),
    estructural INTEGER NOT NULL CHECK (estructural IN (0, 1)),
    tipo TEXT NOT NULL,
    piso INTEGER,
    direccion TEXT,
    clase TEXT NOT NULL,
    q REAL CHECK (q IS NULL OR q >= 0),
    riesgo_caida INTEGER NOT NULL DEFAULT 0 CHECK (riesgo_caida IN (0, 1)),
    observaciones TEXT NOT NULL DEFAULT '',{_PROCEDENCIA_SQL},
    UNIQUE (inspeccion_id, codigo),
    UNIQUE (id, inspeccion_id),
    CHECK (
        (estructural = 1 AND tipo IN {_en(TIPOS_ELEMENTO)} AND clase IN {_en(CLASES)}
            AND direccion IN {_en(DIRECCIONES)} AND piso IS NOT NULL)
        OR (estructural = 0 AND clase IN {_en(NIVELES_NO_ESTRUCTURAL)})
    )
);

CREATE TABLE IF NOT EXISTS evidencia (
    id INTEGER PRIMARY KEY,
    edificacion_id TEXT NOT NULL REFERENCES edificacion (id),
    inspeccion_id TEXT,
    elemento_id INTEGER,
    proposito TEXT NOT NULL DEFAULT '',
    archivo TEXT NOT NULL CHECK (length(trim(archivo)) > 0),
    huella_archivo TEXT CHECK (huella_archivo IS NULL OR length(huella_archivo) = 64),
    origen TEXT NOT NULL DEFAULT '',
    metadatos TEXT NOT NULL DEFAULT '{{}}',
    estado_validacion TEXT NOT NULL DEFAULT 'pendiente' CHECK (estado_validacion IN {_en(ESTADOS_VALIDACION)}),{_PROCEDENCIA_SQL}{_CAMBIOS_SQL},
    FOREIGN KEY (inspeccion_id, edificacion_id) REFERENCES inspeccion (id, edificacion_id),
    FOREIGN KEY (elemento_id, inspeccion_id) REFERENCES elemento_evaluado (id, inspeccion_id),
    CHECK (elemento_id IS NULL OR inspeccion_id IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS ficha_decision (
    id INTEGER PRIMARY KEY,
    inspeccion_id TEXT NOT NULL UNIQUE REFERENCES inspeccion (id),
    actividad_id INTEGER REFERENCES actividad_replicas (id),
    version_id INTEGER NOT NULL REFERENCES version_calibracion (id),
    evaluador_id TEXT NOT NULL REFERENCES evaluador (id),
    r_min REAL CHECK (r_min IS NULL OR (r_min >= 0 AND r_min <= 1.000000001)),
    piso_critico INTEGER,
    direccion_critica TEXT CHECK (direccion_critica IS NULL OR direccion_critica IN {_en(DIRECCIONES)}),
    r_por_piso TEXT NOT NULL DEFAULT '[]',
    banda TEXT NOT NULL CHECK (banda IN {_en(BANDAS_FICHA)}),
    nivel_replicas TEXT NOT NULL CHECK (nivel_replicas IN {_en(NIVELES_REPLICAS)}),
    categoria_r TEXT CHECK (categoria_r IS NULL OR categoria_r IN {cat}),
    categoria_prevalentes TEXT
        CHECK (categoria_prevalentes IS NULL OR categoria_prevalentes IN {_en(CATEGORIAS_PREVALENTES)}),
    categoria_no_estructural TEXT
        CHECK (categoria_no_estructural IS NULL OR categoria_no_estructural IN {_en(CATEGORIAS_NO_ESTRUCTURAL)}),
    dano_no_estructural TEXT NOT NULL CHECK (dano_no_estructural IN {_en(NIVELES_NO_ESTRUCTURAL)}),
    categoria_evaluador TEXT NOT NULL CHECK (categoria_evaluador IN {cat}),
    categoria TEXT NOT NULL CHECK (categoria IN {cat} AND categoria >= categoria_evaluador),
    causa TEXT NOT NULL CHECK (causa IN {_en(CAUSAS)}),
    prioridad TEXT NOT NULL CHECK (prioridad IN {_en(PRIORIDADES)}),
    medida_inmediata TEXT NOT NULL DEFAULT '',
    alertas TEXT NOT NULL DEFAULT '[]',
    n_alertas INTEGER NOT NULL DEFAULT 0 CHECK (n_alertas >= 0),
    n_bloqueantes INTEGER NOT NULL DEFAULT 0 CHECK (n_bloqueantes BETWEEN 0 AND n_alertas),
    explicacion TEXT NOT NULL DEFAULT '[]',
    requiere_segundo_nivel INTEGER NOT NULL CHECK (requiere_segundo_nivel IN (0, 1)),
    aviso_provisional INTEGER NOT NULL CHECK (aviso_provisional IN (0, 1)),
    estado TEXT NOT NULL CHECK (estado IN {_en(ESTADOS_FICHA)}),
    firma_nombre TEXT NOT NULL,
    firma_rol TEXT NOT NULL,
    firma_matricula TEXT,
    informe_entregado INTEGER NOT NULL DEFAULT 0 CHECK (informe_entregado IN (0, 1)),
    informe_entregado_en TEXT,
    informe_medio TEXT CHECK (informe_medio IS NULL OR informe_medio IN {_en(MEDIOS_ENTREGA)}),
    calculado_en TEXT NOT NULL,
    huella_entrada TEXT NOT NULL CHECK (length(huella_entrada) = 64),
    resultado TEXT NOT NULL,{_PROCEDENCIA_SQL}{_CAMBIOS_SQL},
    CHECK (estado <> 'en_revision' OR requiere_segundo_nivel = 1),
    CHECK (informe_entregado = 0 OR (informe_entregado_en IS NOT NULL AND informe_medio IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS revision_segundo_nivel (
    id INTEGER PRIMARY KEY,
    ficha_id INTEGER NOT NULL UNIQUE REFERENCES ficha_decision (id),
    revisor_id TEXT NOT NULL REFERENCES evaluador (id),
    fecha TEXT NOT NULL,
    categoria_evaluador TEXT NOT NULL CHECK (categoria_evaluador IN {cat}),
    categoria_revisor TEXT NOT NULL CHECK (categoria_revisor IN {cat}),
    categoria_final TEXT NOT NULL CHECK (categoria_final = max(categoria_evaluador, categoria_revisor)),
    discrepancia INTEGER NOT NULL CHECK (discrepancia = (categoria_evaluador <> categoria_revisor)),
    dentro_de_plazo INTEGER NOT NULL CHECK (dentro_de_plazo IN (0, 1)),
    remite_evaluacion_detallada INTEGER NOT NULL DEFAULT 0 CHECK (remite_evaluacion_detallada IN (0, 1)),
    firma_revisor INTEGER NOT NULL DEFAULT 0 CHECK (firma_revisor IN (0, 1)),
    alertas TEXT NOT NULL DEFAULT '[]',
    resultado TEXT,
    concepto TEXT NOT NULL CHECK (length(trim(concepto)) > 0),{_PROCEDENCIA_SQL}
);

CREATE TABLE IF NOT EXISTS documento (
    id INTEGER PRIMARY KEY,
    ficha_id INTEGER NOT NULL REFERENCES ficha_decision (id),
    tipo TEXT NOT NULL CHECK (tipo IN {_en(TIPOS_DOCUMENTO)}),
    formato TEXT NOT NULL DEFAULT '',
    ruta TEXT NOT NULL CHECK (length(trim(ruta)) > 0),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),{_PROCEDENCIA_SQL},
    UNIQUE (ficha_id, tipo, ruta, sha256)
);

CREATE TABLE IF NOT EXISTS decision_autoridad (
    id INTEGER PRIMARY KEY,
    ficha_id INTEGER NOT NULL UNIQUE REFERENCES ficha_decision (id),
    autoridad TEXT NOT NULL DEFAULT '',
    acto TEXT NOT NULL CHECK (length(trim(acto)) > 0),
    fecha TEXT NOT NULL,
    categoria_adoptada TEXT CHECK (categoria_adoptada IS NULL OR categoria_adoptada IN {cat}),
    restricciones TEXT NOT NULL DEFAULT '',
    estado TEXT NOT NULL CHECK (estado IN {_en(ESTADOS_DECISION)}),{_PROCEDENCIA_SQL}{_CAMBIOS_SQL}
);

CREATE TABLE IF NOT EXISTS seguimiento (
    id INTEGER PRIMARY KEY,
    decision_id INTEGER NOT NULL REFERENCES decision_autoridad (id),
    intervencion TEXT NOT NULL CHECK (intervencion IN {_en(TIPOS_INTERVENCION)}),
    estado TEXT NOT NULL CHECK (estado IN {_en(ESTADOS_SEGUIMIENTO)}),
    fecha TEXT NOT NULL,
    descripcion TEXT NOT NULL DEFAULT '',{_PROCEDENCIA_SQL}
);

CREATE TABLE IF NOT EXISTS medicion_ensayo (
    id INTEGER PRIMARY KEY,
    edificacion_id TEXT NOT NULL REFERENCES edificacion (id),
    tipo TEXT NOT NULL CHECK (tipo IN {_en(TIPOS_MEDICION)}),
    fecha TEXT NOT NULL,
    magnitud_medida TEXT NOT NULL DEFAULT '',
    valor REAL,
    unidad TEXT NOT NULL DEFAULT '',
    descripcion TEXT NOT NULL DEFAULT '',
    archivo TEXT NOT NULL DEFAULT '',
    huella_archivo TEXT CHECK (huella_archivo IS NULL OR length(huella_archivo) = 64),{_PROCEDENCIA_SQL}
);

CREATE INDEX IF NOT EXISTS ix_inspeccion_edificacion ON inspeccion (edificacion_id, fecha);
CREATE INDEX IF NOT EXISTS ix_inspeccion_evento ON inspeccion (evento_id);
CREATE INDEX IF NOT EXISTS ix_evidencia_edificacion ON evidencia (edificacion_id);
CREATE INDEX IF NOT EXISTS ix_evidencia_inspeccion ON evidencia (inspeccion_id, edificacion_id);
CREATE INDEX IF NOT EXISTS ix_evidencia_elemento ON evidencia (elemento_id, inspeccion_id);
CREATE INDEX IF NOT EXISTS ix_ficha_actividad ON ficha_decision (actividad_id);
CREATE INDEX IF NOT EXISTS ix_ficha_version ON ficha_decision (version_id);
CREATE INDEX IF NOT EXISTS ix_ficha_evaluador ON ficha_decision (evaluador_id);
CREATE INDEX IF NOT EXISTS ix_ficha_estado ON ficha_decision (estado);
CREATE INDEX IF NOT EXISTS ix_revision_revisor ON revision_segundo_nivel (revisor_id);
CREATE INDEX IF NOT EXISTS ix_seguimiento_decision ON seguimiento (decision_id);
CREATE INDEX IF NOT EXISTS ix_medicion_edificacion ON medicion_ensayo (edificacion_id);
"""


def abrir(ruta: Path | str) -> sqlite3.Connection:
    """Abre (o crea) la base de la plataforma con las claves foráneas activas.

    La creación del esquema es idempotente (``CREATE ... IF NOT EXISTS`` en una
    sola transacción): abrir una base existente no cambia sus datos. ``ruta``
    puede ser ``":memory:"``; si es un archivo, se crea su directorio. Las filas
    se devuelven como ``sqlite3.Row``.
    """
    texto = str(ruta)
    es_uri = texto.startswith("file:")
    if texto != ":memory:" and not es_uri:
        Path(texto).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(texto, uri=es_uri)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        _requerir(conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1, "Este SQLite no aplica claves foráneas")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        _requerir(
            version in (0, VERSION_ESQUEMA),
            f"La base {texto} tiene el esquema {version}; este módulo usa el {VERSION_ESQUEMA}",
        )
        conn.executescript(f"BEGIN;\n{_esquema_sql()}\nPRAGMA user_version = {VERSION_ESQUEMA};\nCOMMIT;\n")
    except BaseException:
        conn.close()
        raise
    return conn


# ---------------------------------------------------------------------------
# Registro de evento, réplicas, calibración y evaluadores
# ---------------------------------------------------------------------------


def registrar_evento(
    conn: sqlite3.Connection,
    evento_id: str,
    fecha: str,
    magnitud: float,
    lat: float | None = None,
    lon: float | None = None,
    profundidad_km: float | None = None,
    *,
    tipo_magnitud: str = "Mw",
    descripcion: str = "",
    fuente: str = "SGC",
    creado_por: str = "",
) -> str:
    """Registra el evento sísmico (identificador del SGC; ``lat`` y ``lon`` son las del epicentro).

    Devuelve el identificador. Registrar otra vez el mismo evento con los mismos
    datos no hace nada; con datos distintos lanza :class:`ErrorPlataforma`.
    """
    _verificar_conexion(conn)
    clave = str(evento_id or "").strip()
    _requerir(bool(clave), "El evento sísmico necesita el identificador del SGC")
    datos = {
        "fecha": _validar_fecha(fecha, "la fecha del evento"),
        "magnitud": _numero(magnitud, "La magnitud"),
        "tipo_magnitud": str(tipo_magnitud),
        "epicentro_lat": _numero(lat, "La latitud del epicentro", opcional=True),
        "epicentro_lon": _numero(lon, "La longitud del epicentro", opcional=True),
        "profundidad_km": _numero(profundidad_km, "La profundidad", opcional=True),
        "descripcion": depurar_texto(descripcion),
        "fuente": str(fuente or ""),
    }
    with conn:
        return _insertar_o_verificar(conn, "evento_sismico", {"id": clave}, datos, _procedencia(creado_por))


def registrar_actividad_replicas(
    conn: sqlite3.Connection,
    evento_id: str,
    zona_id: str,
    nivel: str,
    parametros: Mapping[str, Any] | None,
    vigencia_desde: str,
    vigencia_hasta: str | None,
    *,
    creado_por: str = "",
    version_tablas: str | None = None,
    fuente: str = "",
) -> int:
    """Registra el nivel de actividad de réplicas de una zona y su vigencia.

    ``parametros`` (p. ej. los de Reasenberg y Jones y la probabilidad
    calculada) se guarda como JSON. ``fuente`` dice de dónde sale el nivel:
    "rj" (Reasenberg y Jones), "manual" (nivel de la tabla de zonas) o "equipo"
    (fijado por el equipo). La clave es (evento, zona, inicio de la vigencia,
    fuente, nivel): un nivel calculado y uno fijado por el equipo para la misma
    zona y el mismo día son dos registros, y si el equipo cambia el nivel ese
    día queda un registro por nivel. Repetir el mismo registro devuelve su
    identificador; repetirlo con otros datos lanza :class:`ErrorPlataforma`.
    """
    _verificar_conexion(conn)
    _en_vocabulario(nivel, NIVELES_REPLICAS, "el nivel de réplicas")
    if fuente:
        _en_vocabulario(fuente, FUENTES_ACTIVIDAD, "la fuente del nivel de réplicas")
    _requerir(bool(str(zona_id or "").strip()), "La actividad de réplicas necesita la zona")
    desde = _validar_fecha(vigencia_desde, "vigencia_desde")
    hasta = None if vigencia_hasta in (None, "") else _validar_fecha(vigencia_hasta, "vigencia_hasta")
    _requerir(hasta is None or hasta[:10] >= desde[:10], "La vigencia termina antes de empezar")
    with conn:
        _requerir(
            _fila(conn, "SELECT id FROM evento_sismico WHERE id = ?", (evento_id,)) is not None,
            f"El evento {evento_id!r} no está registrado: use registrar_evento antes",
        )
        return _insertar_o_verificar(
            conn,
            "actividad_replicas",
            {"evento_id": evento_id, "zona_id": str(zona_id), "vigencia_desde": desde, "fuente": str(fuente), "nivel": nivel},
            {"parametros": _a_json(parametros or {}), "vigencia_hasta": hasta},
            _procedencia(creado_por, version_tablas=version_tablas),
        )


def _contenido_tablas(tablas: TablasCalibracion) -> dict[str, Any]:
    return {
        "version": tablas.version,
        "estado": tablas.estado,
        "fecha": tablas.fecha,
        "aprobacion": tablas.aprobacion,
        "fuentes": tablas.fuentes,
        "factores": {"eta": tablas.eta, "peso_q": tablas.peso_q, "tabla_propia": tablas.tabla_propia},
        "matriz_decision": tablas.matriz_decision,
        "umbrales": tablas.parametros,
        "notas": list(tablas.notas),
    }


def _guardar_version(conn: sqlite3.Connection, tablas: TablasCalibracion, creado_por: str) -> int:
    contenido = _contenido_tablas(tablas)
    huella_tablas = _sha256_texto(_a_json(contenido))
    previa = _fila(conn, "SELECT id, huella_tablas FROM version_calibracion WHERE version = ?", (tablas.version,))
    if previa is not None:
        _requerir(
            previa["huella_tablas"] == huella_tablas,
            f"La versión de tablas {tablas.version!r} ya está registrada con otro contenido: "
            "las tablas cambiaron sin cambiar de versión",
        )
        return previa["id"]
    datos = {
        "version": tablas.version,
        "estado": tablas.estado,
        "fecha": tablas.fecha,
        "aprobacion": tablas.aprobacion,
        "fuentes": _a_json(contenido["fuentes"]),
        "factores": _a_json(contenido["factores"]),
        "matriz_decision": _a_json(contenido["matriz_decision"]),
        "umbrales": _a_json(contenido["umbrales"]),
        "notas": _a_json(contenido["notas"]),
        "directorio": "" if tablas.directorio is None else Path(tablas.directorio).as_posix(),
        "huella_tablas": huella_tablas,
    }
    return _insertar(conn, "version_calibracion", datos, _procedencia(creado_por, version_tablas=tablas.version))


def tablas_registradas(conn: sqlite3.Connection, version_id: int) -> TablasCalibracion:
    """Reconstruye las tablas de una versión de calibración registrada (factores, matriz, umbrales y notas).

    Sirve para revisar una ficha con exactamente las tablas con que se calculó,
    aunque la tabla eta alterna ya no esté en su archivo. Comprueba la huella del
    contenido y la validez de las tablas; lanza :class:`ErrorPlataforma` si la
    versión no existe o su contenido no coincide con la huella registrada.
    """
    from .tablas import ErrorTablas, validar

    _verificar_conexion(conn)
    fila = _fila(conn, "SELECT * FROM version_calibracion WHERE id = ?", (version_id,))
    _requerir(fila is not None, f"No existe la versión de calibración {version_id}")
    d = _decodificar("version_calibracion", fila)
    factores = d["factores"]
    tablas = TablasCalibracion(
        version=d["version"],
        estado=d["estado"],
        fecha=d["fecha"],
        aprobacion=d["aprobacion"],
        fuentes=dict(d["fuentes"]),
        eta={t: {c: float(v) for c, v in por_clase.items()} for t, por_clase in factores["eta"].items()},
        peso_q={t: float(v) for t, v in factores["peso_q"].items()},
        tabla_propia={t: bool(v) for t, v in factores["tabla_propia"].items()},
        matriz_decision={b: dict(n) for b, n in d["matriz_decision"].items()},
        parametros=d["umbrales"],
        directorio=Path(d["directorio"]) if d["directorio"] else None,
        notas=list(d["notas"]),
    )
    _requerir(
        _sha256_texto(_a_json(_contenido_tablas(tablas))) == d["huella_tablas"],
        f"La versión de calibración {version_id} ({d['version']}) no coincide con su huella registrada",
    )
    try:
        validar(tablas)
    except ErrorTablas as exc:
        raise ErrorPlataforma(f"La versión de calibración {version_id} no es válida: {exc}") from exc
    return tablas


def registrar_version_calibracion(conn: sqlite3.Connection, tablas: TablasCalibracion, *, creado_por: str = "") -> int:
    """Registra una versión de las tablas (factores eta, matriz, umbrales, fecha y aprobación).

    ``huella_tablas`` es el SHA-256 de su contenido: registrar otra vez la misma
    versión devuelve su identificador; si el contenido cambió sin cambiar de
    versión lanza :class:`ErrorPlataforma` (control de calidad 1 del DT).
    """
    _verificar_conexion(conn)
    with conn:
        return _guardar_version(conn, tablas, creado_por)


def _validar_evaluador(ev: Evaluador) -> None:
    _requerir(bool(str(ev.id or "").strip()), "El evaluador no tiene identificador")
    _requerir(bool(str(ev.nombre or "").strip()), f"El evaluador {ev.id!r} no tiene nombre")
    _en_vocabulario(ev.rol, ROLES, "el rol del evaluador")


def _guardar_evaluador(conn: sqlite3.Connection, ev: Evaluador, prov: Mapping[str, Any], formacion: str = "") -> str:
    datos: dict[str, Any] = {
        "nombre": str(ev.nombre).strip(),
        "rol": ev.rol,
        "matricula": (ev.matricula or "").strip() or None,
        "entidad": str(ev.entidad or ""),
    }
    if formacion:
        datos["formacion"] = str(formacion)
    if _fila(conn, "SELECT id FROM evaluador WHERE id = ?", (ev.id,)) is None:
        _insertar(conn, "evaluador", {"id": ev.id, "formacion": str(formacion or ""), **datos}, prov)
    else:
        _actualizar(conn, "evaluador", ev.id, datos, por=prov["creado_por"], motivo="datos del evaluador")
    return ev.id


def registrar_evaluador(
    conn: sqlite3.Connection, evaluador: Evaluador, *, formacion: str = "", creado_por: str = ""
) -> str:
    """Registra o actualiza un evaluador, ingeniero o revisor (rol, matrícula, formación y entidad).

    ``formacion`` es el nivel de formación o certificación (DT, control de
    calidad 5); si se omite se conserva el que ya tenía.
    """
    _verificar_conexion(conn)
    _validar_evaluador(evaluador)
    with conn:
        return _guardar_evaluador(conn, evaluador, _procedencia(creado_por or evaluador.id), formacion)


# ---------------------------------------------------------------------------
# Registro de la evaluación (edificación, inspección, elementos, evidencias, ficha)
# ---------------------------------------------------------------------------


def _validar_coordenadas(lat: Any, lon: Any) -> tuple[float, float]:
    lat_f = _numero(lat, "La latitud de la edificación")
    lon_f = _numero(lon, "La longitud de la edificación")
    (lat_min, lat_max), (lon_min, lon_max) = LIMITES_COLOMBIA["lat"], LIMITES_COLOMBIA["lon"]
    if not (lat_min <= lat_f <= lat_max and lon_min <= lon_f <= lon_max):
        invertidas = lat_min <= lon_f <= lat_max and lon_min <= lat_f <= lon_max
        pista = " (¿latitud y longitud invertidas?)" if invertidas else ""
        raise ErrorPlataforma(
            f"Coordenadas fuera de Colombia: lat={lat_f}, lon={lon_f}{pista}; se esperan grados decimales MAGNA-SIRGAS"
        )
    return lat_f, lon_f


def _validar_edificacion(ed: Edificacion) -> None:
    _requerir(bool(str(ed.id or "").strip()), "La edificación no tiene identificador persistente")
    _requerir(
        re.fullmatch(r"\d{5}", str(ed.municipio_divipola)) is not None,
        f"Código DIVIPOLA de municipio inválido: {ed.municipio_divipola!r} (se esperan 5 dígitos)",
    )
    _en_vocabulario(ed.uso, USOS, "el uso")
    _en_vocabulario(ed.sistema, SISTEMAS, "el sistema estructural")
    _en_vocabulario(ed.epoca, EPOCAS, "la época")
    _requerir(
        isinstance(ed.pisos, int) and not isinstance(ed.pisos, bool) and ed.pisos >= 1,
        f"Número de pisos inválido: {ed.pisos!r}",
    )
    _validar_coordenadas(ed.lat, ed.lon)


def _alertas_como_dict(res: Resultado) -> list[dict[str, Any]]:
    return [asdict(a) if is_dataclass(a) else dict(a) for a in res.alertas]


def _validar_evaluacion(insp: Inspeccion, res: Resultado, nivel_inspeccion: str) -> None:
    """Comprueba que la inspección y su ficha estén completas y sean coherentes antes de guardarlas."""
    _requerir(bool(str(insp.id or "").strip()), "La inspección no tiene identificador")
    _validar_fecha(insp.fecha, "la fecha de la inspección")
    _requerir(bool(str(insp.evento_id or "").strip()), "La inspección no indica el evento sísmico")
    _en_vocabulario(nivel_inspeccion, NIVELES_INSPECCION, "el nivel de la inspección")
    _validar_edificacion(insp.edificacion)
    _validar_evaluador(insp.evaluador)
    codigos: set[str] = set()
    for e in insp.elementos:
        _requerir(e.id not in codigos, f"Elemento repetido en la inspección {insp.id}: {e.id!r}")
        codigos.add(e.id)
        _en_vocabulario(e.tipo, TIPOS_ELEMENTO, f"el tipo del elemento {e.id}")
        _en_vocabulario(e.clase, CLASES, f"la clase del elemento {e.id}")
        _en_vocabulario(e.direccion, DIRECCIONES, f"la dirección del elemento {e.id}")
        _requerir(isinstance(e.piso, int) and not isinstance(e.piso, bool), f"Piso inválido en {e.id}: {e.piso!r}")
        if e.q is not None:
            _requerir(_numero(e.q, f"Q del elemento {e.id}") >= 0, f"Q negativo en el elemento {e.id}")
    for c in insp.prevalentes:
        _en_vocabulario(c.codigo, CONDICIONES_PREVALENTES, "la condición que prevalece")
        _en_vocabulario(c.categoria, CATEGORIAS_PREVALENTES, f"la categoría de la condición {c.codigo}")
    ne = insp.no_estructural
    _en_vocabulario(ne.nivel, NIVELES_NO_ESTRUCTURAL, "el nivel de daño no estructural")
    for x in ne.elementos:
        _en_vocabulario(x.nivel, NIVELES_NO_ESTRUCTURAL, f"el nivel del elemento no estructural {x.tipo}")

    _requerir(res.inspeccion_id == insp.id, f"La ficha es de la inspección {res.inspeccion_id!r}, no de {insp.id!r}")
    _requerir(
        res.edificacion_id == insp.edificacion.id,
        f"La ficha es de la edificación {res.edificacion_id!r}, no de {insp.edificacion.id!r}",
    )
    _requerir(
        res.huella_entrada == insp.huella(),
        "La ficha no se calculó con esta inspección: la huella de entrada no coincide "
        "(¿se modificó la inspección después de evaluarla?)",
    )
    _en_vocabulario(res.categoria, CATEGORIAS, "la categoría de la ficha")
    if res.categoria_r is not None:
        _en_vocabulario(res.categoria_r, CATEGORIAS, "la categoría por R")
    if res.categoria_prevalentes is not None:
        _en_vocabulario(res.categoria_prevalentes, CATEGORIAS_PREVALENTES, "la categoría por condiciones que prevalecen")
    if res.categoria_no_estructural is not None:
        _en_vocabulario(res.categoria_no_estructural, CATEGORIAS_NO_ESTRUCTURAL, "la categoría no estructural (nunca D)")
    _en_vocabulario(res.causa, CAUSAS, "la causa")
    _en_vocabulario(res.prioridad, PRIORIDADES, "la prioridad")
    _en_vocabulario(res.banda, BANDAS_FICHA, "la banda de daño")
    _en_vocabulario(res.nivel_replicas, NIVELES_REPLICAS, "el nivel de réplicas")
    _en_vocabulario(res.estado, ESTADOS_FICHA, "el estado de la ficha")
    if res.r_min is not None:
        r = _numero(res.r_min, "R")
        _requerir(-1e-9 <= r <= 1.0 + 1e-9, f"R fuera de [0, 1]: {r}")
    _requerir(
        (res.r_min is None) == (res.banda == "sin_r"),
        f"R y banda incoherentes (R = {res.r_min!r}, banda {res.banda!r}): la banda es 'sin_r' solo cuando no hay R",
    )
    _requerir(
        bool(res.requiere_segundo_nivel) == (res.estado == "en_revision"),
        "Al registrarse, la ficha está 'en_revision' si y solo si requiere revisión de segundo nivel; "
        "la revisión se registra después con registrar_revision",
    )
    _requerir(
        res.categoria not in ("C", "D") or bool(res.requiere_segundo_nivel),
        f"Toda ficha C o D requiere revisión de segundo nivel (la ficha es {res.categoria})",
    )
    alertas = _alertas_como_dict(res)
    for a in alertas:
        _en_vocabulario(a.get("severidad"), SEVERIDADES_ALERTA, "la severidad de la alerta")
    _requerir(
        not any(a["severidad"] == "bloqueante" for a in alertas) or bool(res.requiere_segundo_nivel),
        "Una ficha con alertas bloqueantes requiere revisión de segundo nivel",
    )
    _requerir(bool(str(res.version_protocolo or "").strip()), "La ficha no registra la versión del protocolo")
    _requerir(bool(str(res.version_tablas or "").strip()), "La ficha no registra la versión de las tablas")
    _validar_fecha(res.calculado_en, "calculado_en")


def _resultado_depurado(res: Resultado) -> dict[str, Any]:
    """Resultado como diccionario JSON, con los textos libres depurados de datos personales."""
    d = _limpiar(res.a_dict() if hasattr(res, "a_dict") else asdict(res))
    d["medida_inmediata"] = depurar_texto(d.get("medida_inmediata"))
    d["explicacion"] = [depurar_texto(t) for t in d.get("explicacion") or []]
    for a in d.get("alertas") or []:
        a["mensaje"] = depurar_texto(a.get("mensaje"))
        a["referencia"] = depurar_texto(a.get("referencia"))
    return d


def _resolver_version(
    conn: sqlite3.Connection, version_tablas: str, version_id: int | None, tablas: TablasCalibracion | None, creado_por: str
) -> int:
    if version_id is not None:
        fila = _fila(conn, "SELECT id, version FROM version_calibracion WHERE id = ?", (version_id,))
        _requerir(fila is not None, f"No existe la versión de calibración {version_id}")
        _requerir(
            fila["version"] == version_tablas,
            f"La ficha se calculó con las tablas {version_tablas!r} y no con la versión {fila['version']!r}",
        )
        return int(version_id)
    fila = _fila(conn, "SELECT id FROM version_calibracion WHERE version = ?", (version_tablas,))
    if fila is not None:
        return int(fila["id"])
    _requerir(
        tablas is not None and tablas.version == version_tablas,
        f"La versión de tablas {version_tablas!r} no está registrada: use registrar_version_calibracion "
        "o pase tablas= a registrar_evaluacion",
    )
    return _guardar_version(conn, tablas, creado_por)


def _vigente(actividad: Mapping[str, Any], dia: str) -> bool:
    hasta = actividad["vigencia_hasta"]
    return actividad["vigencia_desde"][:10] <= dia and (hasta is None or dia <= hasta[:10])


def _resolver_actividad(conn: sqlite3.Connection, insp: Inspeccion, actividad_id: int | None) -> int | None:
    dia = str(insp.fecha)[:10]
    if actividad_id is not None:
        fila = _fila(conn, "SELECT * FROM actividad_replicas WHERE id = ?", (actividad_id,))
        _requerir(fila is not None, f"No existe la actividad de réplicas {actividad_id}")
        _requerir(
            fila["evento_id"] == insp.evento_id and fila["zona_id"] == insp.zona_replicas,
            f"La actividad {actividad_id} es de {fila['evento_id']}/{fila['zona_id']} y la inspección de "
            f"{insp.evento_id}/{insp.zona_replicas}",
        )
        _requerir(_vigente(fila, dia), f"La actividad {actividad_id} no estaba vigente el {dia}")
        return int(actividad_id)
    candidatas = _filas(
        conn,
        "SELECT * FROM actividad_replicas WHERE evento_id = ? AND zona_id = ? ORDER BY vigencia_desde DESC, id DESC",
        (insp.evento_id, insp.zona_replicas),
    )
    for fila in candidatas:
        if _vigente(fila, dia):
            return int(fila["id"])
    return None


def _datos_edificacion(ed: Edificacion) -> dict[str, Any]:
    lat, lon = _validar_coordenadas(ed.lat, ed.lon)
    return {
        "nombre": depurar_texto(ed.nombre),
        "municipio_divipola": str(ed.municipio_divipola),
        "municipio": str(ed.municipio),
        "departamento_divipola": str(ed.municipio_divipola)[:2],
        "departamento": str(ed.departamento),
        "uso": ed.uso,
        "sistema": ed.sistema,
        "taxonomia_gem": str(ed.taxonomia_gem),
        "pisos": int(ed.pisos),
        "epoca": ed.epoca,
        "lat": lat,
        "lon": lon,
        "geometria": _a_json({"type": "Point", "coordinates": [lon, lat]}),
        "crs": CRS_COORDENADAS,
    }


def _guardar_edificacion(conn: sqlite3.Connection, ed: Edificacion, fecha_inspeccion: str, prov: Mapping[str, Any]) -> None:
    """Crea la edificación o actualiza sus datos si la inspección es la más reciente."""
    datos = _datos_edificacion(ed)
    if _fila(conn, "SELECT id FROM edificacion WHERE id = ?", (ed.id,)) is None:
        _insertar(conn, "edificacion", {"id": ed.id, **datos}, prov)
        return
    ultima = _fila(conn, "SELECT max(fecha) AS fecha FROM inspeccion WHERE edificacion_id = ?", (ed.id,))["fecha"]
    if ultima is None or str(fecha_inspeccion) >= str(ultima):
        _actualizar(conn, "edificacion", ed.id, datos, por=prov["creado_por"], motivo=f"inspección del {fecha_inspeccion}")


def _guardar_evidencia(
    conn: sqlite3.Connection,
    *,
    edificacion_id: str,
    inspeccion_id: str | None,
    elemento_id: int | None,
    proposito: str,
    archivo: str,
    origen: str,
    prov: Mapping[str, Any],
    dir_evidencias: Path | str | None = None,
    sha256: str | None = None,
    metadatos: Mapping[str, Any] | None = None,
) -> int:
    nombre = str(archivo or "").strip()
    _requerir(bool(nombre), "Evidencia sin archivo")
    meta = dict(metadatos or {})
    huella_archivo = None if sha256 is None else _validar_sha256(sha256, "La huella de la evidencia")
    if huella_archivo is None and dir_evidencias is not None:
        base = Path(dir_evidencias).resolve()
        ruta = (base / nombre).resolve()
        if ruta.is_file() and base in ruta.parents:
            huella_archivo = sha256_archivo(ruta)
            meta["tamano_bytes"] = ruta.stat().st_size
    meta.setdefault("archivo_verificado", huella_archivo is not None)
    datos = {
        "edificacion_id": edificacion_id,
        "inspeccion_id": inspeccion_id,
        "elemento_id": elemento_id,
        "proposito": str(proposito or ""),
        "archivo": nombre,
        "huella_archivo": huella_archivo,
        "origen": str(origen or ""),
        "metadatos": _a_json(meta),
        "estado_validacion": "pendiente",
    }
    return _insertar(conn, "evidencia", datos, prov)


def _fotos(lista: Iterable[str] | None) -> list[str]:
    """Nombres de fotografía no vacíos (un campo de imagen sin respuesta no es una evidencia)."""
    return [str(f).strip() for f in (lista or []) if f is not None and str(f).strip()]


def _ids_de_evaluacion(conn: sqlite3.Connection, inspeccion_id: str) -> tuple[list[int], list[int]]:
    elementos = [f["id"] for f in _filas(conn, "SELECT id FROM elemento_evaluado WHERE inspeccion_id = ? ORDER BY id", (inspeccion_id,))]
    evidencias = [f["id"] for f in _filas(conn, "SELECT id FROM evidencia WHERE inspeccion_id = ? ORDER BY id", (inspeccion_id,))]
    return elementos, evidencias


def _sin_instante(d: Mapping[str, Any]) -> str:
    return _a_json({k: v for k, v in d.items() if k != "calculado_en"})


def registrar_evaluacion(
    conn: sqlite3.Connection,
    inspeccion: Inspeccion,
    resultado: Resultado,
    actividad_id: int | None = None,
    version_id: int | None = None,
    *,
    tablas: TablasCalibracion | None = None,
    nivel_inspeccion: str = "care",
    dir_evidencias: Path | str | None = None,
) -> dict[str, Any]:
    """Guarda una inspección con su ficha de decisión, en una sola transacción.

    Crea o actualiza el evaluador y la edificación (sus datos se actualizan solo
    si la inspección es la más reciente; la inspección guarda además el uso, el
    sistema, la taxonomía, los pisos y la época con que se evaluó), y crea la
    inspección, sus elementos evaluados (los no estructurales con
    ``estructural = 0``), una evidencia por fotografía (de elemento, de condición
    que prevalece, no estructural o general) y la ficha.

    La ficha debe ser la que calculó el motor para esta inspección: su
    ``huella_entrada`` debe ser ``inspeccion.huella()``, una ficha C o D o con
    alertas bloqueantes debe requerir revisión y su estado debe ser
    "en_revision" si y solo si la requiere. El evento debe estar registrado.
    ``version_id`` y ``actividad_id`` se buscan si se omiten (la versión por su
    nombre, que se registra desde ``tablas`` si hace falta; la actividad por
    evento, zona y fecha). ``dir_evidencias`` permite calcular la huella de cada
    fotografía. Registrar otra vez la misma inspección con la misma ficha
    devuelve los identificadores existentes (``existente`` = True) sin tocar
    nada; con otra ficha lanza :class:`ErrorPlataforma` (relación 1 a 1).

    Devuelve un diccionario con ``inspeccion_id``, ``ficha_id``,
    ``edificacion_id``, ``evaluador_id``, ``evento_id``, ``actividad_id``,
    ``version_id``, ``elementos``, ``evidencias``, ``existente``, ``estado``
    (el vigente de la ficha) y ``revision_id`` (la revisión de segundo nivel
    registrada, o ``None``).
    """
    _verificar_conexion(conn)
    _validar_evaluacion(inspeccion, resultado, nivel_inspeccion)
    huella_entrada = inspeccion.huella()
    res = _resultado_depurado(resultado)
    ed, ev, ne = inspeccion.edificacion, inspeccion.evaluador, inspeccion.no_estructural
    with conn:
        _requerir(
            _fila(conn, "SELECT id FROM evento_sismico WHERE id = ?", (inspeccion.evento_id,)) is not None,
            f"El evento {inspeccion.evento_id!r} no está registrado: use registrar_evento antes",
        )
        previa = _fila(conn, "SELECT huella_entrada FROM inspeccion WHERE id = ?", (inspeccion.id,))
        if previa is not None:
            _requerir(
                previa["huella_entrada"] == huella_entrada,
                f"La inspección {inspeccion.id!r} ya está registrada con otro contenido (huella distinta); "
                "una inspección nueva necesita otro identificador",
            )
            ficha = _fila(
                conn,
                "SELECT id, actividad_id, version_id, resultado, estado FROM ficha_decision WHERE inspeccion_id = ?",
                (inspeccion.id,),
            )
            _requerir(ficha is not None, f"La inspección {inspeccion.id!r} está registrada sin ficha")
            _requerir(
                _sin_instante(json.loads(ficha["resultado"])) == _sin_instante(res),
                f"La inspección {inspeccion.id!r} ya tiene ficha (relación 1 a 1) y el resultado nuevo es distinto",
            )
            elementos, evidencias = _ids_de_evaluacion(conn, inspeccion.id)
            rev = _fila(conn, "SELECT id FROM revision_segundo_nivel WHERE ficha_id = ?", (ficha["id"],))
            return {
                "inspeccion_id": inspeccion.id,
                "ficha_id": ficha["id"],
                "edificacion_id": ed.id,
                "evaluador_id": ev.id,
                "evento_id": inspeccion.evento_id,
                "actividad_id": ficha["actividad_id"],
                "version_id": ficha["version_id"],
                "elementos": elementos,
                "evidencias": evidencias,
                "existente": True,
                "estado": ficha["estado"],
                "revision_id": None if rev is None else rev["id"],
            }

        version_id = _resolver_version(conn, resultado.version_tablas, version_id, tablas, ev.id)
        actividad_id = _resolver_actividad(conn, inspeccion, actividad_id)
        prov = _procedencia(ev.id, resultado.version_protocolo, resultado.version_tablas)
        _guardar_evaluador(conn, ev, prov)
        _guardar_edificacion(conn, ed, inspeccion.fecha, prov)

        prevalentes = [
            {"codigo": c.codigo, "categoria": c.categoria, "descripcion": depurar_texto(c.descripcion), "n_fotos": len(c.fotos)}
            for c in inspeccion.prevalentes
        ]
        no_estructural = {
            "nivel": ne.nivel,
            "riesgo_caida": bool(ne.riesgo_caida),
            "area_aislable": bool(ne.area_aislable),
            "gas_o_electrico": bool(ne.gas_o_electrico),
            "perdida_servicios": bool(ne.perdida_servicios),
            "medida_inmediata": depurar_texto(ne.medida_inmediata),
            "n_elementos": len(ne.elementos),
        }
        _insertar(
            conn,
            "inspeccion",
            {
                "id": inspeccion.id,
                "edificacion_id": ed.id,
                "evento_id": inspeccion.evento_id,
                "fecha": str(inspeccion.fecha).strip(),
                "nivel": nivel_inspeccion,
                "zona_replicas": str(inspeccion.zona_replicas or ""),
                "condiciones_prevalentes": _a_json(prevalentes),
                "no_estructural": _a_json(no_estructural),
                "uso": ed.uso,
                "sistema": ed.sistema,
                "taxonomia_gem": str(ed.taxonomia_gem),
                "pisos": int(ed.pisos),
                "epoca": ed.epoca,
                "version_formulario": str(inspeccion.version_formulario or ""),
                "origen": str(inspeccion.origen or ""),
                "observaciones": depurar_texto(inspeccion.observaciones),
                "huella_entrada": huella_entrada,
            },
            prov,
        )

        comun = {
            "edificacion_id": ed.id,
            "inspeccion_id": inspeccion.id,
            "origen": inspeccion.origen,
            "prov": prov,
            "dir_evidencias": dir_evidencias,
        }
        elementos: list[int] = []
        evidencias: list[int] = []
        for e in inspeccion.elementos:
            eid = _insertar(
                conn,
                "elemento_evaluado",
                {
                    "inspeccion_id": inspeccion.id,
                    "codigo": e.id,
                    "estructural": 1,
                    "tipo": e.tipo,
                    "piso": e.piso,
                    "direccion": e.direccion,
                    "clase": e.clase,
                    "q": None if e.q is None else float(e.q),
                    "riesgo_caida": 0,
                    "observaciones": depurar_texto(e.observaciones),
                },
                prov,
            )
            elementos.append(eid)
            for foto in _fotos(e.fotos):
                evidencias.append(_guardar_evidencia(conn, elemento_id=eid, proposito="elemento", archivo=foto, **comun))
        for i, x in enumerate(ne.elementos, start=1):
            eid = _insertar(
                conn,
                "elemento_evaluado",
                {
                    "inspeccion_id": inspeccion.id,
                    "codigo": f"NE-{i}",
                    "estructural": 0,
                    "tipo": str(x.tipo),
                    "piso": None,
                    "direccion": None,
                    "clase": x.nivel,
                    "q": None,
                    "riesgo_caida": bool(x.riesgo_caida),
                    "observaciones": "",
                },
                prov,
            )
            elementos.append(eid)
            for foto in _fotos(x.fotos):
                evidencias.append(
                    _guardar_evidencia(conn, elemento_id=eid, proposito="elemento_no_estructural", archivo=foto, **comun)
                )
        for c in inspeccion.prevalentes:
            for foto in _fotos(c.fotos):
                evidencias.append(
                    _guardar_evidencia(conn, elemento_id=None, proposito=f"prevalente:{c.codigo}", archivo=foto, **comun)
                )
        for foto in _fotos(ne.fotos):
            evidencias.append(_guardar_evidencia(conn, elemento_id=None, proposito="no_estructural", archivo=foto, **comun))
        for clave in sorted(inspeccion.fotos_generales):
            for foto in _fotos(inspeccion.fotos_generales[clave]):
                evidencias.append(
                    _guardar_evidencia(conn, elemento_id=None, proposito=f"general:{clave}", archivo=foto, **comun)
                )

        alertas = res["alertas"]
        ficha_id = _insertar(
            conn,
            "ficha_decision",
            {
                "inspeccion_id": inspeccion.id,
                "actividad_id": actividad_id,
                "version_id": version_id,
                "evaluador_id": ev.id,
                "r_min": res["r_min"],
                "piso_critico": res["piso_critico"],
                "direccion_critica": res["direccion_critica"],
                "r_por_piso": _a_json(res["r_por_piso"]),
                "banda": res["banda"],
                "nivel_replicas": res["nivel_replicas"],
                "categoria_r": res["categoria_r"],
                "categoria_prevalentes": res["categoria_prevalentes"],
                "categoria_no_estructural": res["categoria_no_estructural"],
                "dano_no_estructural": ne.nivel,
                "categoria_evaluador": res["categoria"],
                "categoria": res["categoria"],
                "causa": res["causa"],
                "prioridad": res["prioridad"],
                "medida_inmediata": res["medida_inmediata"],
                "alertas": _a_json(alertas),
                "n_alertas": len(alertas),
                "n_bloqueantes": sum(1 for a in alertas if a.get("severidad") == "bloqueante"),
                "explicacion": _a_json(res["explicacion"]),
                "requiere_segundo_nivel": bool(res["requiere_segundo_nivel"]),
                "aviso_provisional": bool(res["aviso_provisional"]),
                "estado": res["estado"],
                "firma_nombre": str(ev.nombre).strip(),
                "firma_rol": ev.rol,
                "firma_matricula": (ev.matricula or "").strip() or None,
                "calculado_en": str(res["calculado_en"]).strip(),
                "huella_entrada": res["huella_entrada"],
                "resultado": _a_json(res),
            },
            prov,
        )
    return {
        "inspeccion_id": inspeccion.id,
        "ficha_id": ficha_id,
        "edificacion_id": ed.id,
        "evaluador_id": ev.id,
        "evento_id": inspeccion.evento_id,
        "actividad_id": actividad_id,
        "version_id": version_id,
        "elementos": elementos,
        "evidencias": evidencias,
        "existente": False,
        "estado": res["estado"],
        "revision_id": None,
    }


# ---------------------------------------------------------------------------
# Revisión de segundo nivel, documentos e informe
# ---------------------------------------------------------------------------


def _parametros_version(conn: sqlite3.Connection, version_id: int | None) -> dict[str, Any]:
    if version_id is None:
        return {}
    fila = _fila(conn, "SELECT umbrales FROM version_calibracion WHERE id = ?", (version_id,))
    return {} if fila is None else json.loads(fila["umbrales"])


def _plazo_horas(conn: sqlite3.Connection, version_id: int | None) -> float:
    cfg = _parametros_version(conn, version_id).get("revision_segundo_nivel", {})
    return float(cfg.get("plazo_horas", PLAZO_REVISION_HORAS))


def _prioridad_revisada(conn: sqlite3.Connection, ficha: Mapping[str, Any], categoria: str, propuesta: Any) -> str:
    """Prioridad tras la revisión: la del registro, la de la tabla de la versión o, sin tabla, «alta»; nunca baja."""
    actual = ficha["prioridad"]
    if propuesta is not None:
        _en_vocabulario(propuesta, PRIORIDADES, "la prioridad del registro de revisión")
    elif categoria == ficha["categoria"]:
        propuesta = actual
    else:
        tabla = _parametros_version(conn, ficha["version_id"]).get("prioridad", {})
        clave = "esencial" if ficha["uso"] in USOS_ESENCIALES else "otro"
        propuesta = tabla.get(categoria, {}).get(clave, "alta")
        if propuesta not in PRIORIDADES:
            propuesta = "alta"
    return max(actual, propuesta, key=PRIORIDADES.index)


def _resoluciones(registro: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolución o justificación de cada alerta, tomada del registro de la revisión (depurada)."""
    salida = []
    for a in registro.get("alertas") or []:
        _requerir(isinstance(a, Mapping) and a.get("codigo"), f"Alerta sin código en el registro de revisión: {a!r}")
        _en_vocabulario(a.get("severidad"), SEVERIDADES_ALERTA, f"la severidad de la alerta {a.get('codigo')}")
        resolucion = depurar_texto(str(a.get("resolucion") or "")).strip()
        _requerir(bool(resolucion), f"La alerta {a['codigo']} no tiene resolución ni justificación en la revisión")
        salida.append({"codigo": str(a["codigo"]), "severidad": a["severidad"], "resolucion": resolucion})
    return salida


def registrar_revision(
    conn: sqlite3.Connection,
    ficha_id: int,
    registro: Mapping[str, Any],
    *,
    revisor: Evaluador | None = None,
    resultado: Resultado | None = None,
) -> int:
    """Guarda la revisión de segundo nivel y actualiza la ficha; devuelve el id de la revisión.

    ``registro`` es el que devuelve ``revision.aplicar_concepto`` (``revisor_id``,
    ``fecha``, ``categoria_evaluador``, ``categoria_revisor``, ``categoria_final``,
    ``discrepancia``, ``dentro_de_plazo``, ``concepto``; opcionales ``prioridad``,
    ``remite_evaluacion_detallada``, ``firma_revisor`` y ``alertas``, la
    resolución o justificación de cada alerta). Comprueba que la categoría final
    sea la más restrictiva, que el revisor esté registrado (o se pase en
    ``revisor``), tenga rol "revisor" o "ingeniero" con matrícula y no sea quien
    firmó la ficha, que cada alerta de la ficha tenga su resolución cuando el
    registro las trae y que la ficha no tenga ya una revisión.

    La ficha queda con la categoría final, estado "emitida", sin aviso
    provisional y con la prioridad de la categoría final (nunca menor que la
    anterior). Si el revisor sube la categoría, la causa pasa a
    «revision_segundo_nivel» y la medida inmediata se borra (ya no basta para
    volver a ocupar). Con ``firma_revisor`` (la inspección la hizo alguien sin
    matrícula de ingeniero) la ficha queda firmada por el revisor. El cambio
    queda en ``cambios``. ``resultado`` (la copia revisada de
    ``aplicar_concepto``) se guarda depurado en la revisión; la columna
    ``resultado`` de la ficha conserva lo que calculó el motor. Si falta
    ``dentro_de_plazo`` se calcula con el plazo de la versión (24 h por defecto)
    desde ``calculado_en``, contando una fecha sin hora hasta el final del día.
    """
    _verificar_conexion(conn)
    faltan = [
        k
        for k in ("revisor_id", "fecha", "categoria_evaluador", "categoria_revisor", "categoria_final", "concepto")
        if k not in registro
    ]
    _requerir(not faltan, f"Faltan campos en el registro de revisión: {', '.join(faltan)}")
    cat_ev, cat_rev, cat_fin = registro["categoria_evaluador"], registro["categoria_revisor"], registro["categoria_final"]
    for valor, campo in (
        (cat_ev, "la categoría del evaluador"),
        (cat_rev, "la categoría del revisor"),
        (cat_fin, "la categoría final"),
    ):
        _en_vocabulario(valor, CATEGORIAS, campo)
    _requerir(
        cat_fin == mas_restrictiva(cat_ev, cat_rev),
        f"La categoría final debe ser la más restrictiva entre {cat_ev} y {cat_rev}, no {cat_fin}",
    )
    discrepancia = cat_ev != cat_rev
    if "discrepancia" in registro:
        _requerir(bool(registro["discrepancia"]) == discrepancia, "El campo discrepancia no coincide con las categorías")
    fecha = _validar_fecha(registro["fecha"], "la fecha de la revisión")
    concepto = depurar_texto(str(registro["concepto"] or "")).strip()
    _requerir(bool(concepto), "La revisión de segundo nivel deja un concepto escrito")
    revisor_id = str(registro["revisor_id"])
    firma_revisor = bool(registro.get("firma_revisor", False))
    resoluciones = _resoluciones(registro)
    with conn:
        ficha = _fila(
            conn,
            "SELECT f.*, i.uso AS uso FROM ficha_decision f JOIN inspeccion i ON i.id = f.inspeccion_id WHERE f.id = ?",
            (ficha_id,),
        )
        _requerir(ficha is not None, f"No existe la ficha {ficha_id}")
        _requerir(
            _fila(conn, "SELECT id FROM revision_segundo_nivel WHERE ficha_id = ?", (ficha_id,)) is None,
            f"La ficha {ficha_id} ya tiene revisión de segundo nivel",
        )
        _requerir(
            cat_ev == ficha["categoria_evaluador"],
            f"El registro dice que el evaluador propuso {cat_ev} y la ficha {ficha_id} tiene {ficha['categoria_evaluador']}",
        )
        if registro.get("alertas") is not None:
            en_ficha = sorted(a.get("codigo") for a in json.loads(ficha["alertas"] or "[]"))
            _requerir(
                sorted(a["codigo"] for a in resoluciones) == en_ficha,
                "La revisión debe resolver o justificar cada alerta de la ficha "
                f"(ficha: {', '.join(en_ficha) or 'ninguna'}; revisión: {', '.join(a['codigo'] for a in resoluciones) or 'ninguna'})",
            )
        if resultado is not None:
            _requerir(
                resultado.inspeccion_id == ficha["inspeccion_id"] and resultado.categoria == cat_fin,
                "La ficha revisada no corresponde a la ficha o a la categoría final del registro",
            )
        if revisor is not None:
            _requerir(revisor.id == revisor_id, "El revisor dado no es el del registro")
            _validar_evaluador(revisor)
            _guardar_evaluador(conn, revisor, _procedencia(revisor.id))
        fila_rev = _fila(conn, "SELECT * FROM evaluador WHERE id = ?", (revisor_id,))
        _requerir(
            fila_rev is not None,
            f"El revisor {revisor_id!r} no está registrado: páselo en revisor= o use registrar_evaluador",
        )
        _requerir(
            fila_rev["rol"] in ROLES_REVISOR and bool((fila_rev["matricula"] or "").strip()),
            f"El revisor {revisor_id!r} debe tener rol revisor o ingeniero y matrícula profesional",
        )
        _requerir(
            revisor_id != ficha["evaluador_id"],
            "La revisión de segundo nivel la hace una persona distinta de quien firmó la ficha",
        )
        calculado = _instante(ficha["calculado_en"])
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", fecha):
            _requerir(
                fecha >= calculado.date().isoformat(),
                f"La revisión ({fecha}) es anterior a la ficha ({ficha['calculado_en']})",
            )
        else:
            _requerir(
                _horas_entre(calculado, _instante(fecha)) >= 0,
                f"La revisión ({fecha}) es anterior a la ficha ({ficha['calculado_en']})",
            )
        if registro.get("dentro_de_plazo") is None:
            horas = _horas_entre(calculado, _instante(fecha, fin_del_dia=True))
            dentro = horas <= _plazo_horas(conn, ficha["version_id"])
        else:
            dentro = bool(registro["dentro_de_plazo"])
        rev_id = _insertar(
            conn,
            "revision_segundo_nivel",
            {
                "ficha_id": ficha_id,
                "revisor_id": revisor_id,
                "fecha": fecha,
                "categoria_evaluador": cat_ev,
                "categoria_revisor": cat_rev,
                "categoria_final": cat_fin,
                "discrepancia": discrepancia,
                "dentro_de_plazo": dentro,
                "remite_evaluacion_detallada": bool(registro.get("remite_evaluacion_detallada", False)),
                "firma_revisor": firma_revisor,
                "alertas": _a_json(resoluciones),
                "resultado": None if resultado is None else _a_json(_resultado_depurado(resultado)),
                "concepto": concepto,
            },
            _procedencia(revisor_id, ficha["version_protocolo"], ficha["version_tablas"]),
        )
        prioridad = _prioridad_revisada(conn, ficha, cat_fin, registro.get("prioridad"))
        nuevos: dict[str, Any] = {"categoria": cat_fin, "estado": "emitida", "aviso_provisional": False, "prioridad": prioridad}
        if cat_fin != cat_ev:
            nuevos.update(causa=CAUSA_REVISION, medida_inmediata="")
        if firma_revisor:
            nuevos.update(
                firma_nombre=str(fila_rev["nombre"]).strip(),
                firma_rol=fila_rev["rol"],
                firma_matricula=(fila_rev["matricula"] or "").strip() or None,
            )
        _actualizar(conn, "ficha_decision", ficha_id, nuevos, por=revisor_id, motivo="revisión de segundo nivel")
    return rev_id


def registrar_documento(
    conn: sqlite3.Connection,
    ficha_id: int,
    tipo: str,
    ruta: Path | str,
    sha256: str | None = None,
    *,
    creado_por: str = "",
) -> int:
    """Registra un documento generado para la ficha: "ficha", "informe" o "aviso" (provisional).

    Si ``sha256`` es ``None`` se calcula del archivo. Registrar otra vez el mismo
    documento (misma ruta y huella) devuelve su identificador; una versión nueva
    del archivo queda como otro registro.
    """
    _verificar_conexion(conn)
    _en_vocabulario(tipo, TIPOS_DOCUMENTO, "el tipo de documento")
    ruta_p = Path(ruta)
    if sha256 is None:
        _requerir(ruta_p.is_file(), f"No existe el documento {ruta_p} para calcular su huella")
        sha256 = sha256_archivo(ruta_p)
    huella = _validar_sha256(sha256, "La huella del documento")
    texto_ruta = ruta_p.as_posix()
    with conn:
        ficha = _fila(conn, "SELECT id, version_protocolo, version_tablas FROM ficha_decision WHERE id = ?", (ficha_id,))
        _requerir(ficha is not None, f"No existe la ficha {ficha_id}")
        previo = _fila(
            conn,
            "SELECT id FROM documento WHERE ficha_id = ? AND tipo = ? AND ruta = ? AND sha256 = ?",
            (ficha_id, tipo, texto_ruta, huella),
        )
        if previo is not None:
            return previo["id"]
        return _insertar(
            conn,
            "documento",
            {
                "ficha_id": ficha_id,
                "tipo": tipo,
                "formato": ruta_p.suffix.lower().lstrip("."),
                "ruta": texto_ruta,
                "sha256": huella,
            },
            _procedencia(creado_por, ficha["version_protocolo"], ficha["version_tablas"]),
        )


def registrar_entrega_informe(conn: sqlite3.Connection, ficha_id: int, fecha: str, medio: str, *, por: str = "") -> None:
    """Anota la entrega del informe a los ocupantes (fecha y medio; nunca su contacto).

    Exige que la ficha esté emitida (mientras la revisión de segundo nivel está
    pendiente se entrega el aviso provisional) y que su informe esté registrado.
    """
    _verificar_conexion(conn)
    _en_vocabulario(medio, MEDIOS_ENTREGA, "el medio de entrega del informe")
    fecha = _validar_fecha(fecha, "la fecha de entrega del informe")
    with conn:
        ficha = _fila(conn, "SELECT id, estado FROM ficha_decision WHERE id = ?", (ficha_id,))
        _requerir(ficha is not None, f"No existe la ficha {ficha_id}")
        _requerir(
            ficha["estado"] == "emitida",
            "La ficha está en revisión de segundo nivel: mientras tanto se entrega el aviso provisional "
            "y el informe definitivo se entrega cuando la ficha se emite",
        )
        _requerir(
            _fila(conn, "SELECT id FROM documento WHERE ficha_id = ? AND tipo = 'informe'", (ficha_id,)) is not None,
            f"La ficha {ficha_id} no tiene informe registrado: use registrar_documento(..., 'informe', ...) antes",
        )
        _actualizar(
            conn,
            "ficha_decision",
            ficha_id,
            {"informe_entregado": True, "informe_entregado_en": fecha, "informe_medio": medio},
            por=por,
            motivo="entrega del informe a los ocupantes",
        )


# ---------------------------------------------------------------------------
# Autoridad, seguimiento, mediciones y evidencias directas
# ---------------------------------------------------------------------------


def registrar_decision_autoridad(
    conn: sqlite3.Connection,
    ficha_id: int,
    acto: str,
    fecha: str,
    restricciones: str = "",
    estado: str = "vigente",
    *,
    autoridad: str = "",
    categoria_adoptada: str | None = None,
    creado_por: str = "",
) -> int:
    """Registra la decisión de la autoridad competente sobre una ficha (a lo sumo una por ficha).

    ``acto`` identifica el acto administrativo; ``categoria_adoptada`` es la
    categoría que adopta la autoridad, que es quien decide.
    """
    _verificar_conexion(conn)
    _requerir(bool(str(acto or "").strip()), "La decisión de la autoridad necesita el acto que la adopta")
    fecha = _validar_fecha(fecha, "la fecha de la decisión")
    _en_vocabulario(estado, ESTADOS_DECISION, "el estado de la decisión")
    if categoria_adoptada is not None:
        _en_vocabulario(categoria_adoptada, CATEGORIAS, "la categoría adoptada")
    with conn:
        ficha = _fila(conn, "SELECT id, version_protocolo, version_tablas FROM ficha_decision WHERE id = ?", (ficha_id,))
        _requerir(ficha is not None, f"No existe la ficha {ficha_id}")
        _requerir(
            _fila(conn, "SELECT id FROM decision_autoridad WHERE ficha_id = ?", (ficha_id,)) is None,
            f"La ficha {ficha_id} ya tiene decisión de la autoridad (relación 1 a 0..1): use actualizar_estado_decision",
        )
        return _insertar(
            conn,
            "decision_autoridad",
            {
                "ficha_id": ficha_id,
                "autoridad": str(autoridad or ""),
                "acto": str(acto).strip(),
                "fecha": fecha,
                "categoria_adoptada": categoria_adoptada,
                "restricciones": depurar_texto(restricciones),
                "estado": estado,
            },
            _procedencia(creado_por, ficha["version_protocolo"], ficha["version_tablas"]),
        )


def actualizar_estado_decision(
    conn: sqlite3.Connection, decision_id: int, estado: str, *, restricciones: str | None = None, por: str = ""
) -> bool:
    """Cambia el estado (y, si se dan, las restricciones) de una decisión de la autoridad."""
    _verificar_conexion(conn)
    _en_vocabulario(estado, ESTADOS_DECISION, "el estado de la decisión")
    nuevos: dict[str, Any] = {"estado": estado}
    if restricciones is not None:
        nuevos["restricciones"] = depurar_texto(restricciones)
    with conn:
        return _actualizar(conn, "decision_autoridad", decision_id, nuevos, por=por, motivo="estado de la decisión")


def registrar_seguimiento(
    conn: sqlite3.Connection,
    decision_id: int,
    intervencion: str,
    estado: str,
    fecha: str,
    descripcion: str = "",
    *,
    creado_por: str = "",
) -> int:
    """Registra el seguimiento de una intervención (reparación, refuerzo, demolición, medida inmediata...)."""
    _verificar_conexion(conn)
    _en_vocabulario(intervencion, TIPOS_INTERVENCION, "la intervención")
    _en_vocabulario(estado, ESTADOS_SEGUIMIENTO, "el estado del seguimiento")
    fecha = _validar_fecha(fecha, "la fecha del seguimiento")
    with conn:
        decision = _fila(
            conn,
            "SELECT d.id, f.version_protocolo, f.version_tablas FROM decision_autoridad d "
            "JOIN ficha_decision f ON f.id = d.ficha_id WHERE d.id = ?",
            (decision_id,),
        )
        _requerir(decision is not None, f"No existe la decisión de la autoridad {decision_id}")
        return _insertar(
            conn,
            "seguimiento",
            {
                "decision_id": decision_id,
                "intervencion": intervencion,
                "estado": estado,
                "fecha": fecha,
                "descripcion": depurar_texto(descripcion),
            },
            _procedencia(creado_por, decision["version_protocolo"], decision["version_tablas"]),
        )


def registrar_medicion(
    conn: sqlite3.Connection,
    edificacion_id: str,
    tipo: str,
    fecha: str,
    *,
    magnitud_medida: str = "",
    valor: float | None = None,
    unidad: str = "",
    descripcion: str = "",
    archivo: str = "",
    sha256: str | None = None,
    creado_por: str = "",
    version_tablas: str | None = None,
) -> int:
    """Registra una medición o ensayo de la edificación (vibración ambiental, ensayo, monitoreo)."""
    _verificar_conexion(conn)
    _en_vocabulario(tipo, TIPOS_MEDICION, "el tipo de medición o ensayo")
    fecha = _validar_fecha(fecha, "la fecha de la medición")
    datos = {
        "edificacion_id": edificacion_id,
        "tipo": tipo,
        "fecha": fecha,
        "magnitud_medida": str(magnitud_medida or ""),
        "valor": _numero(valor, "El valor medido", opcional=True),
        "unidad": str(unidad or ""),
        "descripcion": depurar_texto(descripcion),
        "archivo": str(archivo or ""),
        "huella_archivo": None if sha256 is None else _validar_sha256(sha256, "La huella del archivo"),
    }
    with conn:
        _requerir(
            _fila(conn, "SELECT id FROM edificacion WHERE id = ?", (edificacion_id,)) is not None,
            f"La edificación {edificacion_id!r} no está registrada",
        )
        return _insertar(conn, "medicion_ensayo", datos, _procedencia(creado_por, version_tablas=version_tablas))


def registrar_evidencia(
    conn: sqlite3.Connection,
    edificacion_id: str,
    archivo: str,
    origen: str,
    *,
    proposito: str = "",
    inspeccion_id: str | None = None,
    sha256: str | None = None,
    metadatos: Mapping[str, Any] | None = None,
    dir_evidencias: Path | str | None = None,
    creado_por: str = "",
) -> int:
    """Registra una evidencia asociada directamente a la edificación (o a una de sus inspecciones).

    Para reportes ciudadanos o formularios en papel digitalizados (Figura 6); las
    fotografías de los elementos las registra :func:`registrar_evaluacion`.
    """
    _verificar_conexion(conn)
    with conn:
        _requerir(
            _fila(conn, "SELECT id FROM edificacion WHERE id = ?", (edificacion_id,)) is not None,
            f"La edificación {edificacion_id!r} no está registrada",
        )
        return _guardar_evidencia(
            conn,
            edificacion_id=edificacion_id,
            inspeccion_id=inspeccion_id,
            elemento_id=None,
            proposito=proposito,
            archivo=archivo,
            origen=origen,
            prov=_procedencia(creado_por),
            dir_evidencias=dir_evidencias,
            sha256=sha256,
            metadatos=metadatos,
        )


def validar_evidencia(conn: sqlite3.Connection, evidencia_id: int, estado: str, *, por: str = "") -> bool:
    """Cambia el estado de validación de una evidencia ("pendiente", "validada" o "rechazada")."""
    _verificar_conexion(conn)
    _en_vocabulario(estado, ESTADOS_VALIDACION, "el estado de validación")
    with conn:
        return _actualizar(
            conn, "evidencia", evidencia_id, {"estado_validacion": estado}, por=por, motivo="validación de la evidencia"
        )


# ---------------------------------------------------------------------------
# Consultas
# ---------------------------------------------------------------------------


def obtener_ficha(conn: sqlite3.Connection, ficha_id: int) -> dict[str, Any] | None:
    """Ficha de decisión como diccionario (columnas JSON leídas), o ``None`` si no existe."""
    fila = _fila(conn, "SELECT * FROM ficha_decision WHERE id = ?", (ficha_id,))
    return None if fila is None else _decodificar("ficha_decision", fila)


def cola_revision(conn: sqlite3.Connection, ahora: str | None = None) -> list[dict[str, Any]]:
    """Fichas pendientes de revisión de segundo nivel, de la más urgente a la menos urgente.

    Orden: prioridad (alta primero), categoría (D primero) y tiempo restante del
    plazo. Cada entrada trae la edificación, la categoría propuesta, las
    alertas, los motivos, ``vence_en`` (``calculado_en`` más el plazo de la
    versión), ``horas_restantes`` y ``vencida`` respecto de ``ahora`` (ISO 8601;
    por defecto, el instante actual).
    """
    instante = _instante(ahora) if ahora else datetime.now(timezone.utc)
    filas = _filas(
        conn,
        """
        SELECT f.id AS ficha_id, f.inspeccion_id, i.edificacion_id, e.nombre AS edificacion, e.municipio,
               e.municipio_divipola, e.departamento, i.uso, i.evento_id, i.fecha AS fecha_inspeccion,
               f.categoria, f.prioridad, f.causa, f.r_min, f.banda, f.nivel_replicas, f.n_alertas,
               f.n_bloqueantes, f.alertas, f.aviso_provisional, f.calculado_en, f.evaluador_id, f.firma_nombre,
               f.version_id, f.version_protocolo, f.version_tablas
        FROM ficha_decision f
        JOIN inspeccion i ON i.id = f.inspeccion_id
        JOIN edificacion e ON e.id = i.edificacion_id
        WHERE f.estado = 'en_revision'
        """,
    )
    cola = []
    for f in filas:
        plazo = _plazo_horas(conn, f["version_id"])
        vence = _instante(f["calculado_en"]) + timedelta(hours=plazo)
        restantes = _horas_entre(instante, vence)
        alertas = json.loads(f.pop("alertas"))
        motivos = []
        if f["categoria"] in ("C", "D"):
            motivos.append(f"categoría {f['categoria']}")
        no_informativas = sum(1 for a in alertas if a.get("severidad") != "informativa")
        if no_informativas:
            n_b = f["n_bloqueantes"]
            motivos.append(
                f"{no_informativas} {'alerta de advertencia o bloqueante' if no_informativas == 1 else 'alertas de advertencia o bloqueantes'}"
                f" ({n_b} {'bloqueante' if n_b == 1 else 'bloqueantes'})"
            )
        f.update(
            alertas=[a.get("codigo") for a in alertas],
            motivos=motivos,
            aviso_provisional=bool(f["aviso_provisional"]),
            plazo_horas=plazo,
            vence_en=vence.isoformat(timespec="seconds"),
            horas_restantes=round(restantes, 2),
            vencida=restantes < 0,
        )
        cola.append(f)
    cola.sort(
        key=lambda f: (-PRIORIDADES.index(f["prioridad"]), -CATEGORIAS.index(f["categoria"]), f["horas_restantes"], f["ficha_id"])
    )
    return cola


def historial(conn: sqlite3.Connection, edificacion_id: str) -> list[dict[str, Any]]:
    """Inspecciones de una edificación con su ficha, de la más antigua a la más reciente.

    Cada entrada trae el evento, la ficha (R, banda, categorías, prioridad,
    estado, versiones), la revisión de segundo nivel, la decisión de la
    autoridad con sus seguimientos, los documentos y los cambios posteriores.
    """
    filas = _filas(
        conn,
        """
        SELECT i.id AS inspeccion_id, i.fecha, i.nivel AS nivel_inspeccion, i.evento_id,
               ev.fecha AS evento_fecha, ev.magnitud AS evento_magnitud, i.zona_replicas,
               i.uso, i.sistema, i.taxonomia_gem, i.pisos, i.epoca,
               f.id AS ficha_id, f.actividad_id, f.version_id, f.r_min, f.banda, f.piso_critico,
               f.direccion_critica, f.nivel_replicas, f.categoria_evaluador, f.categoria, f.causa, f.prioridad,
               f.estado, f.requiere_segundo_nivel, f.aviso_provisional, f.medida_inmediata, f.n_alertas,
               f.informe_entregado, f.informe_entregado_en, f.informe_medio, f.evaluador_id, f.firma_nombre,
               f.firma_matricula, f.version_protocolo, f.version_tablas, f.calculado_en, f.huella_entrada, f.cambios
        FROM inspeccion i
        JOIN evento_sismico ev ON ev.id = i.evento_id
        LEFT JOIN ficha_decision f ON f.inspeccion_id = i.id
        WHERE i.edificacion_id = ?
        ORDER BY i.fecha, f.calculado_en, i.id
        """,
        (edificacion_id,),
    )
    salida = []
    for f in filas:
        d = _decodificar("ficha_decision", f)
        ficha_id = d["ficha_id"]
        rev = _fila(conn, "SELECT * FROM revision_segundo_nivel WHERE ficha_id = ?", (ficha_id,))
        dec = _fila(conn, "SELECT * FROM decision_autoridad WHERE ficha_id = ?", (ficha_id,))
        if dec is not None:
            dec = _decodificar("decision_autoridad", dec)
            dec["seguimientos"] = _filas(
                conn, "SELECT * FROM seguimiento WHERE decision_id = ? ORDER BY fecha, id", (dec["id"],)
            )
        d["revision"] = None if rev is None else _decodificar("revision_segundo_nivel", rev)
        d["decision_autoridad"] = dec
        d["documentos"] = _filas(
            conn, "SELECT id, tipo, formato, ruta, sha256, creado_en FROM documento WHERE ficha_id = ? ORDER BY id", (ficha_id,)
        )
        d["n_elementos"] = _fila(
            conn, "SELECT count(*) AS n FROM elemento_evaluado WHERE inspeccion_id = ?", (d["inspeccion_id"],)
        )["n"]
        d["n_evidencias"] = _fila(conn, "SELECT count(*) AS n FROM evidencia WHERE inspeccion_id = ?", (d["inspeccion_id"],))["n"]
        salida.append(d)
    return salida


def edificaciones(conn: sqlite3.Connection, evento_id: str | None = None) -> list[dict[str, Any]]:
    """Una entrada por edificación con los datos de su última ficha (estado vigente).

    La última ficha es la de la inspección más reciente. Con ``evento_id`` solo
    se consideran las inspecciones de ese evento (y las edificaciones que
    tienen alguna); sin él aparecen todas, con ``ficha_id = None`` si no tienen
    ficha.
    """
    if evento_id is not None:
        union, filtro, params = "JOIN", "AND i.evento_id = ?", (evento_id,)
    else:
        union, filtro, params = "LEFT JOIN", "", ()
    filas = _filas(
        conn,
        f"""
        SELECT e.id AS edificacion_id, e.nombre, e.municipio, e.municipio_divipola, e.departamento,
               e.departamento_divipola, e.uso, e.sistema, e.taxonomia_gem, e.pisos, e.epoca, e.lat, e.lon,
               i.id AS inspeccion_id, i.fecha AS fecha_inspeccion, i.evento_id,
               f.id AS ficha_id, f.categoria, f.r_min, f.banda, f.piso_critico, f.direccion_critica,
               f.nivel_replicas, f.prioridad, f.causa, f.estado, f.requiere_segundo_nivel, f.aviso_provisional,
               f.informe_entregado, f.version_protocolo, f.version_tablas, f.calculado_en
        FROM edificacion e
        {union} inspeccion i ON i.edificacion_id = e.id {filtro}
        LEFT JOIN ficha_decision f ON f.inspeccion_id = i.id
        ORDER BY e.id, i.fecha, f.calculado_en, f.id
        """,
        params,
    )
    ultimas: dict[str, dict[str, Any]] = {}
    conteo: dict[str, int] = {}
    for f in filas:
        clave = f["edificacion_id"]
        if f["inspeccion_id"] is not None:
            conteo[clave] = conteo.get(clave, 0) + 1
        if clave not in ultimas or f["ficha_id"] is not None:
            ultimas[clave] = f
    salida = []
    for clave, f in ultimas.items():
        d = _decodificar("ficha_decision", f)
        d["esencial"] = d["uso"] in USOS_ESENCIALES
        d["n_inspecciones"] = conteo.get(clave, 0)
        d["nombre_categoria"] = NOMBRE_CATEGORIA.get(d["categoria"]) if d["categoria"] else None
        salida.append(d)
    return salida


def resumen(conn: sqlite3.Connection, evento_id: str | None = None) -> dict[str, Any]:
    """Resumen territorial: estado vigente (última ficha) por categoría, prioridad, estado y municipio.

    Incluye los indicadores de gestión del DT: fichas C o D emitidas con
    revisión de segundo nivel (meta 100 %), revisiones dentro del plazo e
    informes entregados a los ocupantes (meta ≥ 95 %). Los porcentajes son
    ``None`` cuando no hay casos.
    """
    vigentes = [e for e in edificaciones(conn, evento_id) if e["ficha_id"] is not None]
    por_categoria = {c: 0 for c in CATEGORIAS}
    por_prioridad = {p: 0 for p in PRIORIDADES}
    por_estado = {s: 0 for s in ESTADOS_FICHA}
    esenciales = {c: 0 for c in CATEGORIAS}
    por_municipio: dict[str, dict[str, Any]] = {}
    por_departamento: dict[str, dict[str, Any]] = {}
    for e in vigentes:
        por_categoria[e["categoria"]] += 1
        por_prioridad[e["prioridad"]] += 1
        por_estado[e["estado"]] += 1
        if e["esencial"]:
            esenciales[e["categoria"]] += 1
        m = por_municipio.setdefault(
            e["municipio_divipola"],
            {"municipio": e["municipio"], "departamento": e["departamento"], "total": 0, **{c: 0 for c in CATEGORIAS}},
        )
        m["total"] += 1
        m[e["categoria"]] += 1
        dpto = por_departamento.setdefault(
            e["departamento_divipola"], {"departamento": e["departamento"], "total": 0, **{c: 0 for c in CATEGORIAS}}
        )
        dpto["total"] += 1
        dpto[e["categoria"]] += 1

    filtro, params = ("WHERE i.evento_id = ?", (evento_id,)) if evento_id is not None else ("", ())
    fichas = _filas(
        conn,
        f"""
        SELECT f.id, f.categoria, f.estado, f.informe_entregado, r.id AS revision_id, r.dentro_de_plazo
        FROM ficha_decision f
        JOIN inspeccion i ON i.id = f.inspeccion_id
        LEFT JOIN revision_segundo_nivel r ON r.ficha_id = f.id
        {filtro}
        """,
        params,
    )

    def porcentaje(parte: int, total: int) -> float | None:
        return None if total == 0 else round(100.0 * parte / total, 1)

    emitidas = [f for f in fichas if f["estado"] == "emitida"]
    cd_emitidas = [f for f in emitidas if f["categoria"] in ("C", "D")]
    cd_revisadas = [f for f in cd_emitidas if f["revision_id"] is not None]
    revisiones = [f for f in fichas if f["revision_id"] is not None]
    a_tiempo = [f for f in revisiones if f["dentro_de_plazo"]]
    entregados = [f for f in emitidas if f["informe_entregado"]]
    return {
        "aviso": AVISO_LABORATORIO,
        "evento_id": evento_id,
        "total_edificaciones": len(vigentes),
        "total_fichas": len(fichas),
        "por_categoria": por_categoria,
        "por_prioridad": por_prioridad,
        "por_estado": por_estado,
        "esenciales_por_categoria": esenciales,
        "por_municipio": dict(sorted(por_municipio.items())),
        "por_departamento": dict(sorted(por_departamento.items())),
        "pendientes_revision": sum(1 for f in fichas if f["estado"] == "en_revision"),
        "indicadores": {
            "fichas_cd_emitidas": len(cd_emitidas),
            "fichas_cd_emitidas_con_revision": len(cd_revisadas),
            "porcentaje_cd_con_revision": porcentaje(len(cd_revisadas), len(cd_emitidas)),
            "revisiones": len(revisiones),
            "revisiones_dentro_de_plazo": len(a_tiempo),
            "porcentaje_revisiones_a_tiempo": porcentaje(len(a_tiempo), len(revisiones)),
            "fichas_emitidas": len(emitidas),
            "informes_entregados": len(entregados),
            "porcentaje_informes_entregados": porcentaje(len(entregados), len(emitidas)),
        },
    }


# ---------------------------------------------------------------------------
# Exportación e integridad
# ---------------------------------------------------------------------------


COLUMNA_AVISO_CSV = "aviso_laboratorio"
"""Última columna de cada CSV exportado: el aviso de laboratorio, para que ningún archivo circule sin él."""
_INICIOS_DE_FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _celda_csv(valor: Any) -> Any:
    """Valor de una celda CSV: vacío si es nulo; un texto que una hoja de cálculo leería como fórmula
    (empieza por =, +, -, @, tabulación o retorno de carro) lleva delante un apóstrofo."""
    if valor is None:
        return ""
    if isinstance(valor, str) and valor.startswith(_INICIOS_DE_FORMULA):
        return "'" + valor
    return valor


def exportar_csv(conn: sqlite3.Connection, directorio: Path | str) -> list[Path]:
    """Exporta cada tabla a ``<directorio>/<tabla>.csv`` (UTF-8 sin BOM, una fila por registro).

    Las columnas son las de la tabla, en su orden, más ``aviso_laboratorio`` al
    final con el aviso de laboratorio en cada fila; los valores nulos quedan
    vacíos y las columnas JSON en JSON compacto. Los textos que empiezan por =,
    +, -, @, tabulación o retorno de carro llevan delante un apóstrofo, para que
    Excel o LibreOffice no los evalúen como fórmulas al abrir el archivo.
    Escribe además ``LEEME.txt`` con el aviso de laboratorio. Devuelve las rutas
    de los CSV en el orden de :data:`TABLAS`.
    """
    _verificar_conexion(conn)
    destino = Path(directorio)
    destino.mkdir(parents=True, exist_ok=True)
    rutas = []
    for tabla in TABLAS:
        cur = conn.execute(f"SELECT * FROM {tabla} ORDER BY id")
        nombres = [d[0] for d in cur.description]
        ruta = destino / f"{tabla}.csv"
        with ruta.open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.writer(fh)
            escritor.writerow(nombres + [COLUMNA_AVISO_CSV])
            for fila in cur:
                escritor.writerow([_celda_csv(v) for v in fila] + [AVISO_LABORATORIO])
        rutas.append(ruta)
    (destino / "LEEME.txt").write_text(
        f"{AVISO_LABORATORIO}\n\n"
        f"Exportación de la plataforma pre-CaRe (protocolo {VERSION_PROTOCOLO}, esquema {VERSION_ESQUEMA}), {_ahora()}.\n"
        "Un archivo CSV por tabla, en UTF-8, con encabezado y una fila por registro. Coordenadas en grados\n"
        f"decimales {CRS_COORDENADAS} (MAGNA-SIRGAS); municipios con código DIVIPOLA; taxonomía GEM.\n"
        "Cada registro trae su procedencia: creado_en, creado_por, version_protocolo, version_tablas y huella.\n"
        f"La última columna ({COLUMNA_AVISO_CSV}) repite en cada fila el aviso de laboratorio.\n"
        "Los textos que empiezan por =, +, -, @, tabulación o retorno de carro llevan delante un apóstrofo (')\n"
        "para que una hoja de cálculo no los evalúe como fórmulas; quítelo si reimporta los datos.\n"
        "No contiene datos personales de los ocupantes.\n",
        encoding="utf-8",
    )
    return rutas


_PROPIEDADES_GEOJSON: tuple[str, ...] = (
    "edificacion_id",
    "nombre",
    "municipio",
    "municipio_divipola",
    "departamento",
    "departamento_divipola",
    "uso",
    "esencial",
    "sistema",
    "taxonomia_gem",
    "pisos",
    "epoca",
    "n_inspecciones",
    "ficha_id",
    "inspeccion_id",
    "evento_id",
    "fecha_inspeccion",
    "categoria",
    "nombre_categoria",
    "r_min",
    "banda",
    "piso_critico",
    "direccion_critica",
    "nivel_replicas",
    "prioridad",
    "causa",
    "estado",
    "requiere_segundo_nivel",
    "aviso_provisional",
    "informe_entregado",
    "version_protocolo",
    "version_tablas",
    "calculado_en",
)


def exportar_geojson(conn: sqlite3.Connection, ruta: Path | str, evento_id: str | None = None) -> Path:
    """Exporta una FeatureCollection (RFC 7946) con una entidad por edificación y su última ficha.

    Geometría ``Point`` con coordenadas [lon, lat] (6 decimales); propiedades
    con la categoría, R (``r_min``), la banda, la prioridad, el estado, la causa,
    el nivel de réplicas y las versiones del protocolo y de las tablas. El aviso
    de laboratorio va como miembro adicional de la colección.
    """
    _verificar_conexion(conn)
    entidades = []
    for e in edificaciones(conn, evento_id):
        lon, lat = round(float(e["lon"]), 6), round(float(e["lat"]), 6)
        entidades.append(
            {
                "type": "Feature",
                "id": e["edificacion_id"],
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {k: e[k] for k in _PROPIEDADES_GEOJSON},
            }
        )
    coleccion: dict[str, Any] = {"type": "FeatureCollection"}
    if entidades:
        lons = [f["geometry"]["coordinates"][0] for f in entidades]
        lats = [f["geometry"]["coordinates"][1] for f in entidades]
        coleccion["bbox"] = [min(lons), min(lats), max(lons), max(lats)]
    coleccion.update(
        {
            "aviso": AVISO_LABORATORIO,
            "version_protocolo": VERSION_PROTOCOLO,
            "generado_en": _ahora(),
            "evento_id": evento_id,
            "features": entidades,
        }
    )
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(_limpiar(coleccion), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destino


def verificar_huellas(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Recalcula la huella de cada registro y devuelve los que no coinciden (vacía si todo cuadra)."""
    diferencias = []
    for tabla in TABLAS:
        for fila in _filas(conn, f"SELECT * FROM {tabla} ORDER BY id"):
            calculada = _huella_registro(fila)
            if fila["huella"] != calculada:
                diferencias.append({"tabla": tabla, "id": fila["id"], "guardada": fila["huella"], "calculada": calculada})
    return diferencias


__all__ = [
    "VERSION_ESQUEMA",
    "ENTIDADES_FIGURA_6",
    "TABLAS",
    "COLUMNAS_PROCEDENCIA",
    "TABLAS_CON_CAMBIOS",
    "NIVELES_INSPECCION",
    "TIPOS_MEDICION",
    "TIPOS_INTERVENCION",
    "ESTADOS_SEGUIMIENTO",
    "ESTADOS_DECISION",
    "ESTADOS_VALIDACION",
    "TIPOS_DOCUMENTO",
    "MEDIOS_ENTREGA",
    "MARCA_DATO_PERSONAL",
    "CAUSA_REVISION",
    "COLUMNA_AVISO_CSV",
    "FUENTES_ACTIVIDAD",
    "ErrorPlataforma",
    "depurar_texto",
    "sha256_archivo",
    "abrir",
    "registrar_evento",
    "registrar_actividad_replicas",
    "registrar_version_calibracion",
    "tablas_registradas",
    "registrar_evaluador",
    "registrar_evaluacion",
    "registrar_revision",
    "registrar_documento",
    "registrar_entrega_informe",
    "registrar_decision_autoridad",
    "actualizar_estado_decision",
    "registrar_seguimiento",
    "registrar_medicion",
    "registrar_evidencia",
    "validar_evidencia",
    "obtener_ficha",
    "cola_revision",
    "historial",
    "edificaciones",
    "resumen",
    "exportar_csv",
    "exportar_geojson",
    "verificar_huellas",
]
