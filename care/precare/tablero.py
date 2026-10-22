# SPDX-License-Identifier: GPL-3.0-or-later
"""Tablero territorial estático del prototipo pre-CaRe (un solo HTML autocontenido).

:func:`generar_tablero` lee la plataforma (la base SQLite de
``precare.plataforma``) por su interfaz pública, es decir, la exportación
GeoJSON con la última ficha de cada edificación y la cola de revisión, y
escribe un HTML sin recursos externos (estilos, guion y mapa en línea) con:

- el resumen por categoría y por municipio;
- la cola de revisión de segundo nivel, de la más urgente a la menos urgente
  (prioridad, categoría y vencimiento, el mismo orden de ``plataforma.cola_revision``);
- la tabla de edificaciones con categoría, R, prioridad y estado;
- un mapa SVG con un punto por edificación coloreado por categoría, en
  proyección equirectangular: x = x0 + (λ − λmín)·cos φ0·s, y = y0 + (φmáx − φ)·s,
  con φ0 la latitud media y s píxeles por grado.

Las categorías usan los colores de estado (bueno, advertencia, serio, crítico)
y siempre llevan su letra y su nombre, para no depender solo del color. Los
puntos que caen uno encima de otro se reparten en un círculo alrededor de su
posición real, con una guía hasta ella. :func:`html_tablero` arma el HTML a
partir de registros ya normalizados, sin base de datos.

Es un tablero de laboratorio: muestra resultados de pruebas en un entorno
controlado, no datos de campo.
"""

from __future__ import annotations

import html
import json
import math
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from . import AVISO_LABORATORIO, VERSION_PROTOCOLO, __version__
from .documentos import (
    COLOR_CATEGORIA,
    COLOR_SIN_CATEGORIA,
    color_texto_sobre,
    formato_decimal,
    formato_fecha_hora,
    leer_fecha_hora,
)
from .modelo import CATEGORIAS, NOMBRE_CATEGORIA, USOS

ANCHO_MAPA: int = 720
ALTO_MAPA: int = 520
MARGEN_SUP, MARGEN_DER, MARGEN_INF, MARGEN_IZQ = 20, 20, 40, 66
RELLENO_PX: float = 40.0
"""Separación mínima entre los puntos extremos y el borde del área del mapa."""
RADIO_PUNTO: float = 9.0
RADIO_ZONA: float = 14.0
"""Radio del área sensible de cada punto (24 px o más de diámetro)."""
PLAZO_HORAS_POR_DEFECTO: float = 24.0
KM_POR_GRADO: float = 111.32

ORDEN_PRIORIDAD: dict[str, int] = {"alta": 0, "media": 1, "baja": 2}
ESTADOS: dict[str, str] = {"en_revision": "En revisión", "emitida": "Emitida"}

# Nombres con los que la plataforma puede entregar cada dato (se toma el primero presente).
_ALIAS_EDIFICACION: dict[str, tuple[str, ...]] = {
    "edificacion_id": ("edificacion_id", "id_edificacion", "edificacion", "id"),
    "nombre": ("nombre", "edificacion_nombre", "nombre_edificacion"),
    "municipio": ("municipio", "municipio_nombre", "nombre_municipio"),
    "divipola": ("municipio_divipola", "divipola", "codigo_divipola"),
    "departamento": ("departamento",),
    "uso": ("uso",),
    "categoria": ("categoria", "categoria_final", "ficha_categoria"),
    "r_min": ("r_min", "ficha_r_min", "r", "indice_r"),
    "prioridad": ("prioridad", "ficha_prioridad"),
    "estado": ("estado", "estado_ficha", "ficha_estado"),
    "inspeccion_id": ("inspeccion_id", "id_inspeccion", "inspeccion"),
    "fecha": ("fecha", "fecha_inspeccion", "inspeccion_fecha"),
    "calculado_en": ("calculado_en", "ficha_calculado_en"),
    "n_alertas": ("n_alertas", "num_alertas", "alertas"),
    "lat": ("lat", "latitud"),
    "lon": ("lon", "longitud"),
}
_ALIAS_COLA: dict[str, tuple[str, ...]] = {
    "ficha_id": ("ficha_id", "id_ficha", "ficha", "id"),
    "inspeccion_id": ("inspeccion_id", "id_inspeccion", "inspeccion"),
    "edificacion_id": ("edificacion_id", "id_edificacion"),
    # plataforma.cola_revision entrega el nombre de la edificación en «edificacion».
    "nombre": ("nombre", "edificacion_nombre", "nombre_edificacion", "edificacion"),
    "municipio": ("municipio", "municipio_nombre", "nombre_municipio"),
    "categoria": ("categoria", "categoria_final", "ficha_categoria"),
    "prioridad": ("prioridad",),
    "calculado_en": ("calculado_en",),
    "vence": ("vence", "vence_en", "fecha_limite", "limite", "plazo_hasta"),
    "n_alertas": ("n_alertas", "num_alertas", "alertas"),
}


# ---------------------------------------------------------------------------
# Normalización de lo que entrega la plataforma
# ---------------------------------------------------------------------------


def _aplanar(registro: dict[str, Any], prefijo: str = "") -> dict[str, Any]:
    """Aplana diccionarios anidados: guarda ``padre_hijo`` y, si no existe, ``hijo``."""
    plano: dict[str, Any] = {}
    anidados: list[tuple[str, dict[str, Any]]] = []
    for clave, valor in registro.items():
        if isinstance(valor, dict):
            anidados.append((str(clave), valor))
        else:
            plano[f"{prefijo}{clave}"] = valor
    for clave, valor in anidados:
        for k, v in _aplanar(valor, f"{prefijo}{clave}_").items():
            plano.setdefault(k, v)
        for k, v in _aplanar(valor).items():
            plano.setdefault(k, v)
    return plano


def _tomar(plano: dict[str, Any], alias: tuple[str, ...]) -> Any:
    for nombre in alias:
        valor = plano.get(nombre)
        if valor is None or isinstance(valor, dict):
            continue
        return valor
    return None


def _texto(valor: Any) -> str:
    return "" if valor is None else str(valor)


def _numero(valor: Any) -> float | None:
    if valor is None or valor == "":
        return None
    try:
        x = float(valor)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _conteo(valor: Any) -> int | None:
    if isinstance(valor, (list, tuple)):
        return len(valor)
    x = _numero(valor)
    return int(x) if x is not None else None


def _categoria(valor: Any) -> str | None:
    texto = _texto(valor).strip().upper()
    return texto if texto in CATEGORIAS else None


def normalizar_edificacion(
    propiedades: dict[str, Any], geometria: dict[str, Any] | None = None, id_entidad: Any = None
) -> dict[str, Any]:
    """Registro de edificación del tablero a partir de una entidad GeoJSON (o un dict)."""
    plano = _aplanar(dict(propiedades or {}))
    lat = lon = None
    if isinstance(geometria, dict) and geometria.get("type") == "Point":
        coordenadas = geometria.get("coordinates") or []
        if len(coordenadas) >= 2:
            lon, lat = _numero(coordenadas[0]), _numero(coordenadas[1])
    if lat is None or lon is None:
        lat, lon = _numero(_tomar(plano, _ALIAS_EDIFICACION["lat"])), _numero(_tomar(plano, _ALIAS_EDIFICACION["lon"]))
    a = _ALIAS_EDIFICACION
    edificacion_id = _texto(_tomar(plano, a["edificacion_id"])) or _texto(id_entidad)
    return {
        "edificacion_id": edificacion_id,
        "nombre": _texto(_tomar(plano, a["nombre"])) or edificacion_id,
        "municipio": _texto(_tomar(plano, a["municipio"])),
        "divipola": _texto(_tomar(plano, a["divipola"])),
        "departamento": _texto(_tomar(plano, a["departamento"])),
        "uso": _texto(_tomar(plano, a["uso"])),
        "categoria": _categoria(_tomar(plano, a["categoria"])),
        "r_min": _numero(_tomar(plano, a["r_min"])),
        "prioridad": _texto(_tomar(plano, a["prioridad"])).lower(),
        "estado": _texto(_tomar(plano, a["estado"])),
        "inspeccion_id": _texto(_tomar(plano, a["inspeccion_id"])),
        "fecha": _texto(_tomar(plano, a["fecha"])),
        "calculado_en": _texto(_tomar(plano, a["calculado_en"])),
        "n_alertas": _conteo(_tomar(plano, a["n_alertas"])),
        "lat": lat,
        "lon": lon,
    }


def _vence(calculado_en: str, plazo_horas: float) -> str:
    inicio = leer_fecha_hora(calculado_en)
    return (inicio + timedelta(hours=plazo_horas)).isoformat(timespec="minutes") if inicio else ""


def normalizar_cola(
    filas: Iterable[dict[str, Any]],
    edificaciones: list[dict[str, Any]],
    plazo_horas: float = PLAZO_HORAS_POR_DEFECTO,
) -> list[dict[str, Any]]:
    """Cola de revisión del tablero a partir de las filas de ``plataforma.cola_revision``."""
    por_id = {e["edificacion_id"]: e for e in edificaciones}
    salida = []
    for fila in filas:
        plano = _aplanar(dict(fila))
        a = _ALIAS_COLA
        edificacion_id = _texto(_tomar(plano, a["edificacion_id"]))
        base = por_id.get(edificacion_id, {})
        calculado = _texto(_tomar(plano, a["calculado_en"])) or base.get("calculado_en", "")
        salida.append(
            {
                "ficha_id": _texto(_tomar(plano, a["ficha_id"])),
                "inspeccion_id": _texto(_tomar(plano, a["inspeccion_id"])) or base.get("inspeccion_id", ""),
                "edificacion_id": edificacion_id,
                "nombre": _texto(_tomar(plano, a["nombre"])) or base.get("nombre", edificacion_id),
                "municipio": _texto(_tomar(plano, a["municipio"])) or base.get("municipio", ""),
                "categoria": _categoria(_tomar(plano, a["categoria"])) or base.get("categoria"),
                "prioridad": (_texto(_tomar(plano, a["prioridad"])) or base.get("prioridad", "")).lower(),
                "calculado_en": calculado,
                "vence": _texto(_tomar(plano, a["vence"])) or _vence(calculado, plazo_horas),
                "n_alertas": _conteo(_tomar(plano, a["n_alertas"])),
            }
        )
    return ordenar_cola(salida)


def cola_desde_edificaciones(
    edificaciones: list[dict[str, Any]], plazo_horas: float = PLAZO_HORAS_POR_DEFECTO
) -> list[dict[str, Any]]:
    """Cola de revisión deducida de la última ficha: las que están ``en_revision``."""
    filas = [
        {
            "ficha_id": "",
            "inspeccion_id": e["inspeccion_id"],
            "edificacion_id": e["edificacion_id"],
            "nombre": e["nombre"],
            "municipio": e["municipio"],
            "categoria": e["categoria"],
            "prioridad": e["prioridad"],
            "calculado_en": e["calculado_en"],
            "vence": _vence(e["calculado_en"], plazo_horas),
            "n_alertas": e.get("n_alertas"),
        }
        for e in edificaciones
        if e.get("estado") == "en_revision"
    ]
    return ordenar_cola(filas)


def datos_desde_plataforma(conn: Any, plazo_horas: float = PLAZO_HORAS_POR_DEFECTO) -> dict[str, Any]:
    """Lee la plataforma por su interfaz pública (GeoJSON y cola de revisión)."""
    from . import plataforma  # importación diferida: el tablero solo depende de su interfaz

    with tempfile.TemporaryDirectory(prefix="precare_tablero_") as tmp:
        destino = Path(tmp) / "edificaciones.geojson"
        ruta = plataforma.exportar_geojson(conn, destino) or destino
        coleccion = json.loads(Path(ruta).read_text(encoding="utf-8"))
    edificaciones = [
        normalizar_edificacion(f.get("properties") or {}, f.get("geometry"), f.get("id"))
        for f in coleccion.get("features", [])
    ]
    cola_cruda = plataforma.cola_revision(conn) if hasattr(plataforma, "cola_revision") else None
    if cola_cruda is None:
        cola = cola_desde_edificaciones(edificaciones, plazo_horas)
    else:
        cola = normalizar_cola(cola_cruda, edificaciones, plazo_horas)
    return {"edificaciones": edificaciones, "cola": cola}


# ---------------------------------------------------------------------------
# Orden y resumen
# ---------------------------------------------------------------------------


def _orden_categoria(c: str | None) -> int:
    return -CATEGORIAS.index(c) if c in CATEGORIAS else 1


def ordenar_edificaciones(edificaciones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Priorización: prioridad (alta primero), categoría (D primero), R ascendente, nombre."""
    return sorted(
        edificaciones,
        key=lambda e: (
            ORDEN_PRIORIDAD.get(e.get("prioridad") or "", 9),
            _orden_categoria(e.get("categoria")),
            e["r_min"] if e.get("r_min") is not None else math.inf,
            e.get("nombre") or "",
            e.get("edificacion_id") or "",
        ),
    )


def ordenar_cola(filas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cola de la más urgente a la menos urgente, como ``plataforma.cola_revision``:
    prioridad (alta primero), categoría (D primero) y vencimiento más próximo."""

    def clave(f: dict[str, Any]) -> tuple:
        vence = leer_fecha_hora(f.get("vence"))
        marca = vence.timestamp() if vence is not None else math.inf  # sin zona: hora local
        return (ORDEN_PRIORIDAD.get(f.get("prioridad") or "", 9), _orden_categoria(f.get("categoria")), marca, f.get("nombre") or "")

    return sorted(filas, key=clave)


def resumir(edificaciones: list[dict[str, Any]]) -> dict[str, Any]:
    """Conteos por categoría y por municipio, total, en revisión y prioridad alta."""
    por_categoria = {c: 0 for c in CATEGORIAS}
    sin_categoria = 0
    por_municipio: dict[tuple[str, str], dict[str, Any]] = {}
    for e in edificaciones:
        c = e.get("categoria")
        if c in por_categoria:
            por_categoria[c] += 1
        else:
            sin_categoria += 1
        clave = (e.get("municipio") or "Sin municipio", e.get("divipola") or "")
        fila = por_municipio.setdefault(
            clave,
            {"municipio": clave[0], "divipola": clave[1], "departamento": e.get("departamento") or "", "total": 0, **{k: 0 for k in CATEGORIAS}},
        )
        fila["total"] += 1
        if c in CATEGORIAS:
            fila[c] += 1
    municipios = sorted(por_municipio.values(), key=lambda f: (f["departamento"], f["municipio"]))
    return {
        "total": len(edificaciones),
        "por_categoria": por_categoria,
        "sin_categoria": sin_categoria,
        "por_municipio": municipios,
        "en_revision": sum(1 for e in edificaciones if e.get("estado") == "en_revision"),
        "prioridad_alta": sum(1 for e in edificaciones if e.get("prioridad") == "alta"),
    }


# ---------------------------------------------------------------------------
# Mapa SVG (proyección equirectangular)
# ---------------------------------------------------------------------------


def marco_mapa(
    coordenadas: list[tuple[float, float]], ancho: int = ANCHO_MAPA, alto: int = ALTO_MAPA
) -> dict[str, float]:
    """Escala y origen de la proyección para que todos los puntos quepan con relleno.

    ``coordenadas`` son pares (lat, lon) en grados. La escala ``s`` (px por
    grado) es la misma en los dos ejes y la longitud se multiplica por
    ``k = cos φ0``.
    """
    if not coordenadas:
        raise ValueError("No hay coordenadas para el mapa")
    lats = [la for la, _ in coordenadas]
    lons = [lo for _, lo in coordenadas]
    lat_min, lat_max, lon_min, lon_max = min(lats), max(lats), min(lons), max(lons)
    minimo = 0.05
    if lat_max - lat_min < minimo:
        centro = (lat_max + lat_min) / 2
        lat_min, lat_max = centro - minimo / 2, centro + minimo / 2
    if lon_max - lon_min < minimo:
        centro = (lon_max + lon_min) / 2
        lon_min, lon_max = centro - minimo / 2, centro + minimo / 2
    k = math.cos(math.radians((lat_min + lat_max) / 2))
    ancho_util = ancho - MARGEN_IZQ - MARGEN_DER - 2 * RELLENO_PX
    alto_util = alto - MARGEN_SUP - MARGEN_INF - 2 * RELLENO_PX
    s = min(ancho_util / ((lon_max - lon_min) * k), alto_util / (lat_max - lat_min))
    x0 = MARGEN_IZQ + RELLENO_PX + (ancho_util - (lon_max - lon_min) * k * s) / 2
    y0 = MARGEN_SUP + RELLENO_PX + (alto_util - (lat_max - lat_min) * s) / 2
    return {
        "ancho": float(ancho),
        "alto": float(alto),
        "lat_min": lat_min,
        "lat_max": lat_max,
        "lon_min": lon_min,
        "lon_max": lon_max,
        "k": k,
        "s": s,
        "x0": x0,
        "y0": y0,
    }


def proyectar(lat: float, lon: float, marco: dict[str, float]) -> tuple[float, float]:
    """Proyección equirectangular a píxeles del SVG (y crece hacia el sur)."""
    x = marco["x0"] + (lon - marco["lon_min"]) * marco["k"] * marco["s"]
    y = marco["y0"] + (marco["lat_max"] - lat) * marco["s"]
    return x, y


def desproyectar(x: float, y: float, marco: dict[str, float]) -> tuple[float, float]:
    """Inversa de :func:`proyectar`: (lat, lon) de un píxel."""
    lon = marco["lon_min"] + (x - marco["x0"]) / (marco["k"] * marco["s"])
    lat = marco["lat_max"] - (y - marco["y0"]) / marco["s"]
    return lat, lon


def separar_superpuestos(posiciones: list[tuple[float, float]], radio: float = RADIO_PUNTO) -> list[tuple[float, float]]:
    """Reparte en un círculo los puntos que se tocarían (distancia < 2·radio + 2 px).

    Agrupa por enlace simple; cada grupo de n > 1 puntos se reparte en un
    círculo alrededor de su centroide, de modo que todos queden visibles. Si
    después un punto repartido toca uno de otro grupo (dos municipios cercanos,
    cada uno con varias edificaciones), los dos grupos se unen y se reparten
    juntos; se repite hasta que ningún par se toque (cada vuelta une al menos
    dos grupos, así que termina).
    """
    n = len(posiciones)
    padre = list(range(n))

    def raiz(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    umbral = 2 * radio + 2
    for i in range(n):
        for j in range(i + 1, n):
            if math.dist(posiciones[i], posiciones[j]) < umbral:
                padre[raiz(i)] = raiz(j)
    while True:
        grupos: dict[int, list[int]] = {}
        for i in range(n):
            grupos.setdefault(raiz(i), []).append(i)
        salida = list(posiciones)
        for miembros in grupos.values():
            if len(miembros) < 2:
                continue
            cx = sum(posiciones[i][0] for i in miembros) / len(miembros)
            cy = sum(posiciones[i][1] for i in miembros) / len(miembros)
            m = len(miembros)
            rho = max(1.6 * radio, (2 * radio + 3) * m / (2 * math.pi))
            for orden, i in enumerate(sorted(miembros)):
                angulo = -math.pi / 2 + 2 * math.pi * orden / m
                salida[i] = (cx + rho * math.cos(angulo), cy + rho * math.sin(angulo))
        unidos = False
        for i in range(n):
            for j in range(i + 1, n):
                if raiz(i) != raiz(j) and math.dist(salida[i], salida[j]) < umbral:
                    padre[raiz(i)] = raiz(j)
                    unidos = True
        if not unidos:
            return salida


def _caja_rotulo(texto: str, x: float, y: float, ancla: str) -> tuple[float, float, float, float]:
    """Caja aproximada de un rótulo de 11 px (6 px por carácter) con línea base en ``y``."""
    ancho = 6.0 * len(texto)
    x0 = {"start": x, "end": x - ancho}.get(ancla, x - ancho / 2)
    return (x0, y - 10.0, x0 + ancho, y + 3.0)


def _se_cruzan(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def colocar_rotulos(
    grupos: dict[str, list[int]],
    posiciones: list[tuple[float, float]],
    area: tuple[float, float, float, float],
) -> list[tuple[str, float, float, str]]:
    """Ubica el rótulo de cada grupo debajo, encima, a la derecha o a la izquierda
    de sus puntos: el primer lugar que quede dentro del ``area`` sin tapar puntos
    ni rótulos ya puestos (si ninguno sirve, debajo). Devuelve (texto, x, y, ancla)."""
    margen = RADIO_PUNTO + 2
    cajas_puntos = [(x - margen, y - margen, x + margen, y + margen) for x, y in posiciones]
    puestas: list[tuple[float, float, float, float]] = []
    salida = []
    orden = sorted(grupos.items(), key=lambda kv: (min(posiciones[i][1] for i in kv[1]), kv[0]))
    for texto, indices in orden:
        xs = [posiciones[i][0] for i in indices]
        ys = [posiciones[i][1] for i in indices]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        candidatos = [
            (cx, max(ys) + RADIO_PUNTO + 13, "middle"),
            (cx, min(ys) - RADIO_PUNTO - 5, "middle"),
            (max(xs) + RADIO_PUNTO + 5, cy + 4, "start"),
            (min(xs) - RADIO_PUNTO - 5, cy + 4, "end"),
        ]
        elegido = candidatos[0]
        for x, y, ancla in candidatos:
            caja = _caja_rotulo(texto, x, y, ancla)
            dentro = area[0] <= caja[0] and caja[2] <= area[2] and area[1] <= caja[1] and caja[3] <= area[3]
            libre = not any(_se_cruzan(caja, otra) for otra in cajas_puntos + puestas)
            if dentro and libre:
                elegido = (x, y, ancla)
                break
        puestas.append(_caja_rotulo(texto, *elegido))
        salida.append((texto, *elegido))
    return salida


def _paso_reticula(rango: float) -> float:
    for paso in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        if rango / paso <= 6:
            return paso
    return 30.0


def _grados(valor: float, eje: str) -> str:
    if eje == "lat":
        hemisferio = "N" if valor >= 0 else "S"
    else:
        hemisferio = "E" if valor >= 0 else "O"
    texto = f"{abs(valor):.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{texto}° {hemisferio}"


def _f(x: float) -> str:
    return f"{x:.1f}"


def _e(texto: Any) -> str:
    return html.escape(_texto(texto), quote=True)


def _color(categoria: str | None) -> str:
    return COLOR_CATEGORIA.get(categoria or "", COLOR_SIN_CATEGORIA)


def _etiqueta_estado(estado: str) -> str:
    return ESTADOS.get(estado, estado or "—")


def _etiqueta_uso(uso: str) -> str:
    return USOS.get(uso, uso or "—")


def svg_mapa(edificaciones: list[dict[str, Any]]) -> str:
    """Mapa SVG con un punto por edificación con coordenadas."""
    puntos = [e for e in edificaciones if e.get("lat") is not None and e.get("lon") is not None]
    if not puntos:
        return '<p class="vacio">No hay edificaciones con coordenadas para el mapa.</p>'
    marco = marco_mapa([(e["lat"], e["lon"]) for e in puntos])
    reales = [proyectar(e["lat"], e["lon"], marco) for e in puntos]
    dibujadas = separar_superpuestos(reales, RADIO_PUNTO)
    ancho, alto = int(marco["ancho"]), int(marco["alto"])
    x_izq, x_der = MARGEN_IZQ, ancho - MARGEN_DER
    y_sup, y_inf = MARGEN_SUP, alto - MARGEN_INF
    partes = [
        f'<svg class="mapa" viewBox="0 0 {ancho} {alto}" role="group" aria-labelledby="mapa-titulo">',
        '<title id="mapa-titulo">Edificaciones evaluadas por categoría (proyección equirectangular)</title>',
        f'<rect class="marco" x="{x_izq}" y="{y_sup}" width="{x_der - x_izq}" height="{y_inf - y_sup}"/>',
    ]
    # Retícula de meridianos y paralelos con sus rótulos.
    lat_sup, lon_izq = desproyectar(x_izq, y_sup, marco)
    lat_inf, lon_der = desproyectar(x_der, y_inf, marco)
    paso = _paso_reticula(max(lat_sup - lat_inf, lon_der - lon_izq))
    lat = math.ceil(lat_inf / paso) * paso
    while lat <= lat_sup + 1e-9:
        _, y = proyectar(lat, marco["lon_min"], marco)
        partes.append(f'<line class="reticula" x1="{x_izq}" y1="{_f(y)}" x2="{x_der}" y2="{_f(y)}"/>')
        partes.append(f'<text class="rotulo" x="{x_izq - 6}" y="{_f(y)}" text-anchor="end" dominant-baseline="middle">{_e(_grados(lat, "lat"))}</text>')
        lat += paso
    lon = math.ceil(lon_izq / paso) * paso
    while lon <= lon_der + 1e-9:
        x, _ = proyectar(marco["lat_max"], lon, marco)
        partes.append(f'<line class="reticula" x1="{_f(x)}" y1="{y_sup}" x2="{_f(x)}" y2="{y_inf}"/>')
        partes.append(f'<text class="rotulo" x="{_f(x)}" y="{y_inf + 16}" text-anchor="middle">{_e(_grados(lon, "lon"))}</text>')
        lon += paso
    # Barra de escala (km por píxel iguales en los dos ejes de esta proyección).
    km_por_px = KM_POR_GRADO / marco["s"]
    distancias = [d for d in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000) if d / km_por_px <= 140]
    if distancias:
        d = distancias[-1]
        largo = d / km_por_px
        xb, yb = x_izq + 12, y_inf - 14
        partes.append(f'<line class="escala" x1="{_f(xb)}" y1="{_f(yb)}" x2="{_f(xb + largo)}" y2="{_f(yb)}"/>')
        partes.append(f'<text class="rotulo" x="{_f(xb)}" y="{_f(yb - 6)}">{d} km</text>')
    # Guías hasta la posición real de los puntos desplazados.
    for (xr, yr), (xd, yd) in zip(reales, dibujadas):
        if math.dist((xr, yr), (xd, yd)) > 0.5:
            partes.append(f'<line class="guia" x1="{_f(xr)}" y1="{_f(yr)}" x2="{_f(xd)}" y2="{_f(yd)}"/>')
            partes.append(f'<circle class="origen" cx="{_f(xr)}" cy="{_f(yr)}" r="2"/>')
    # Rótulos de municipio junto a cada grupo de puntos, sin tapar puntos ni otros rótulos.
    grupos: dict[str, list[int]] = {}
    for i, e in enumerate(puntos):
        grupos.setdefault(e.get("municipio") or "", []).append(i)
    grupos.pop("", None)
    area = (x_izq, y_sup, x_der, y_inf)
    for municipio, x, y, ancla in colocar_rotulos(grupos, dibujadas, area):
        partes.append(f'<text class="municipio" x="{_f(x)}" y="{_f(y)}" text-anchor="{ancla}">{_e(municipio)}</text>')
    # Puntos: área sensible, marca con anillo del color de la superficie y letra.
    for e, (x, y) in zip(puntos, dibujadas):
        c = e.get("categoria")
        fondo = _color(c)
        letra = c or "?"
        r_txt = formato_decimal(e.get("r_min"))
        etiqueta = (
            f"{e.get('nombre')}: categoría {letra}"
            + (f" ({NOMBRE_CATEGORIA[c]})" if c in NOMBRE_CATEGORIA else "")
            + f", R {r_txt}, prioridad {e.get('prioridad') or '—'}, {_etiqueta_estado(e.get('estado') or '').lower()}, {e.get('municipio')}"
        )
        partes.append(
            f'<g class="punto" tabindex="0" role="img" aria-label="{_e(etiqueta)}" data-id="{_e(e.get("edificacion_id"))}" '
            f'data-categoria="{_e(letra)}" data-nombre="{_e(e.get("nombre"))}" data-municipio="{_e(e.get("municipio"))}" '
            f'data-r="{_e(r_txt)}" data-prioridad="{_e(e.get("prioridad") or "—")}" data-estado="{_e(_etiqueta_estado(e.get("estado") or ""))}" '
            f'data-lat="{e["lat"]:.6f}" data-lon="{e["lon"]:.6f}">'
            f'<circle class="zona" cx="{_f(x)}" cy="{_f(y)}" r="{RADIO_ZONA:g}" fill="transparent"/>'
            f'<circle class="marca" cx="{_f(x)}" cy="{_f(y)}" r="{RADIO_PUNTO:g}" fill="{fondo}"/>'
            f'<text class="letra" x="{_f(x)}" y="{_f(y)}" fill="{color_texto_sobre(fondo)}" text-anchor="middle" dominant-baseline="central">{_e(letra)}</text>'
            "</g>"
        )
    partes.append("</svg>")
    return "\n".join(partes)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def _insignia(categoria: str | None) -> str:
    fondo = _color(categoria)
    letra = categoria or "?"
    return (
        f'<span class="insignia" style="background:{fondo};color:{color_texto_sobre(fondo)}" aria-hidden="true">'
        f"{_e(letra)}</span>"
    )


def _celda_categoria(categoria: str | None) -> str:
    if categoria in NOMBRE_CATEGORIA:
        return f'{_insignia(categoria)} <span>{_e(categoria)}: {_e(NOMBRE_CATEGORIA[categoria])}</span>'
    return f'{_insignia(None)} <span>Sin categoría</span>'


def _ahora(ahora: str | datetime | None) -> datetime:
    if isinstance(ahora, datetime):
        return ahora
    leido = leer_fecha_hora(ahora) if ahora else None
    return leido or datetime.now().astimezone()


def _vencida(vence: str, ahora: datetime) -> bool | None:
    limite = leer_fecha_hora(vence)
    if limite is None:
        return None
    if (limite.tzinfo is None) != (ahora.tzinfo is None):
        limite = limite.replace(tzinfo=ahora.tzinfo)
    return ahora > limite


def _seccion_resumen(edificaciones: list[dict[str, Any]], cola: list[dict[str, Any]]) -> str:
    r = resumir(edificaciones)
    total = r["total"]
    tiles = [
        '<div class="kpis">',
        f'<div class="kpi"><span class="kpi-etiqueta">Edificaciones evaluadas</span><span class="kpi-valor" id="kpi-total">{total}</span></div>',
        f'<div class="kpi"><span class="kpi-etiqueta">En revisión de segundo nivel</span><span class="kpi-valor" id="kpi-cola">{len(cola)}</span></div>',
        f'<div class="kpi"><span class="kpi-etiqueta">Prioridad alta</span><span class="kpi-valor" id="kpi-alta">{r["prioridad_alta"]}</span></div>',
        "</div>",
        '<ul class="categorias" aria-label="Edificaciones por categoría">',
    ]
    for c in CATEGORIAS:
        n = r["por_categoria"][c]
        porcentaje = f"{round(100 * n / total)} %" if total else "—"
        tiles.append(
            f'<li class="categoria" data-categoria="{c}" data-conteo="{n}">{_insignia(c)}'
            f'<span class="cat-nombre">{_e(c)}: {_e(NOMBRE_CATEGORIA[c])}</span>'
            f'<span class="cat-valor">{n}</span><span class="cat-parte">{porcentaje}</span></li>'
        )
    tiles.append("</ul>")
    if r["sin_categoria"]:
        tiles.append(f'<p class="nota">{r["sin_categoria"]} edificaciones sin ficha calculada.</p>')
    cab = "".join(f'<th scope="col" class="num">{_insignia(c)}<span class="oculto">Categoría </span>{c}</th>' for c in CATEGORIAS)
    filas = []
    for m in r["por_municipio"]:
        celdas = "".join(f'<td class="num" data-categoria="{c}">{m[c]}</td>' for c in CATEGORIAS)
        filas.append(
            f'<tr data-municipio="{_e(m["municipio"])}"><th scope="row">{_e(m["municipio"])}</th>'
            f'<td>{_e(m["divipola"]) or "—"}</td><td>{_e(m["departamento"]) or "—"}</td>{celdas}'
            f'<td class="num total">{m["total"]}</td></tr>'
        )
    tabla = (
        '<h3>Por municipio</h3><div class="desplazable"><table class="tabla" id="tabla-municipios">'
        f'<thead><tr><th scope="col">Municipio</th><th scope="col">DIVIPOLA</th><th scope="col">Departamento</th>{cab}'
        '<th scope="col" class="num">Total</th></tr></thead><tbody>'
        + "".join(filas)
        + "</tbody></table></div>"
    )
    return (
        '<section id="resumen" aria-labelledby="t-resumen"><h2 id="t-resumen">Resumen</h2>'
        + "\n".join(tiles)
        + tabla
        + "</section>"
    )


def _seccion_mapa(edificaciones: list[dict[str, Any]]) -> str:
    conteo = resumir(edificaciones)["por_categoria"]
    leyenda = "".join(
        f'<li>{_insignia(c)}<span>{_e(c)}: {_e(NOMBRE_CATEGORIA[c])} ({conteo[c]})</span></li>' for c in CATEGORIAS
    )
    return (
        '<section id="mapa" aria-labelledby="t-mapa"><h2 id="t-mapa">Mapa</h2>'
        '<figure class="figura-mapa">'
        + svg_mapa(edificaciones)
        + f'<figcaption><ul class="leyenda">{leyenda}</ul>'
        '<p class="nota">Un punto por edificación con su última ficha; proyección equirectangular (MAGNA-SIRGAS tratado como WGS 84). '
        "Los puntos que coinciden se reparten alrededor de su ubicación, marcada con un punto pequeño y una guía. "
        "Los valores de cada punto también están en la tabla de edificaciones.</p></figcaption></figure></section>"
    )


def _seccion_cola(cola: list[dict[str, Any]], ahora: datetime) -> str:
    if not cola:
        cuerpo = '<p class="vacio">No hay fichas pendientes de revisión de segundo nivel.</p>'
    else:
        filas = []
        for f in cola:
            vencida = _vencida(f.get("vence", ""), ahora)
            if vencida is None:
                plazo = '<span class="plazo">Sin plazo</span>'
            elif vencida:
                plazo = '<span class="plazo vencido"><span aria-hidden="true">⚠</span> Vencida</span>'
            else:
                plazo = '<span class="plazo">Pendiente</span>'
            vence = leer_fecha_hora(f.get("vence"))
            filas.append(
                f'<tr data-edificacion="{_e(f.get("edificacion_id"))}" data-categoria="{_e(f.get("categoria") or "")}">'
                f'<td class="num">{_e(formato_fecha_hora(vence) if vence else "—")}</td><td>{plazo}</td>'
                f'<th scope="row">{_e(f.get("nombre"))}<span class="sub">{_e(f.get("edificacion_id"))}</span></th>'
                f'<td>{_e(f.get("municipio")) or "—"}</td><td class="cat">{_celda_categoria(f.get("categoria"))}</td>'
                f'<td>{_e(f.get("prioridad") or "—")}</td><td>{_e(f.get("inspeccion_id")) or "—"}</td>'
                f'<td class="num">{_e(f.get("n_alertas")) if f.get("n_alertas") is not None else "—"}</td></tr>'
            )
        cuerpo = (
            '<div class="desplazable"><table class="tabla" id="tabla-cola"><thead><tr>'
            '<th scope="col">Vence</th><th scope="col">Plazo</th><th scope="col">Edificación</th><th scope="col">Municipio</th>'
            '<th scope="col">Categoría</th><th scope="col">Prioridad</th><th scope="col">Inspección</th><th scope="col" class="num">Alertas</th>'
            "</tr></thead><tbody>" + "".join(filas) + "</tbody></table></div>"
        )
    return (
        '<section id="cola" aria-labelledby="t-cola"><h2 id="t-cola">Cola de revisión de segundo nivel</h2>'
        '<p class="nota">Toda ficha C o D y toda ficha con alertas se revisa en máximo 24 horas; prevalece la categoría más restrictiva.</p>'
        + cuerpo
        + "</section>"
    )


def _seccion_edificaciones(edificaciones: list[dict[str, Any]]) -> str:
    filas = []
    for e in ordenar_edificaciones(edificaciones):
        filas.append(
            f'<tr data-edificacion="{_e(e.get("edificacion_id"))}" data-categoria="{_e(e.get("categoria") or "")}">'
            f'<th scope="row">{_e(e.get("nombre"))}<span class="sub">{_e(e.get("edificacion_id"))}</span></th>'
            f'<td>{_e(e.get("municipio")) or "—"}</td><td>{_e(_etiqueta_uso(e.get("uso") or ""))}</td>'
            f'<td class="cat">{_celda_categoria(e.get("categoria"))}</td>'
            f'<td class="num r">{_e(formato_decimal(e.get("r_min")))}</td>'
            f'<td class="prioridad">{_e(e.get("prioridad") or "—")}</td>'
            f'<td class="estado">{_e(_etiqueta_estado(e.get("estado") or ""))}</td>'
            f'<td>{_e(e.get("inspeccion_id")) or "—"}<span class="sub">{_e(e.get("fecha"))}</span></td></tr>'
        )
    cuerpo = (
        '<div class="desplazable"><table class="tabla" id="tabla-edificaciones"><thead><tr>'
        '<th scope="col">Edificación</th><th scope="col">Municipio</th><th scope="col">Uso</th><th scope="col">Categoría</th>'
        '<th scope="col" class="num">R mínimo</th><th scope="col">Prioridad</th><th scope="col">Estado</th><th scope="col">Inspección</th>'
        "</tr></thead><tbody>" + "".join(filas) + "</tbody></table></div>"
        if filas
        else '<p class="vacio">No hay edificaciones registradas.</p>'
    )
    return (
        '<section id="edificaciones" aria-labelledby="t-edificaciones"><h2 id="t-edificaciones">Edificaciones</h2>'
        '<p class="nota">Ordenadas por prioridad, categoría y R (de menor a mayor).</p>'
        + cuerpo
        + "</section>"
    )


_ESTILO = """
:root {
  color-scheme: light;
  --plano: #f9f9f7; --superficie: #fcfcfb; --tinta: #0b0b0b; --tinta-2: #52514e; --tenue: #898781;
  --reticula: #e1e0d9; --eje: #c3c2b7; --borde: rgba(11,11,11,0.10);
  --aviso-fondo: #fff3d6; --aviso-borde: #9a6700; --aviso-tinta: #3d2a00; --vencido: #b42318;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --plano: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --tenue: #898781;
    --reticula: #2c2c2a; --eje: #383835; --borde: rgba(255,255,255,0.10);
    --aviso-fondo: #3a2c0a; --aviso-borde: #c98500; --aviso-tinta: #fde9b6; --vencido: #ff8a7a;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --plano: #0d0d0d; --superficie: #1a1a19; --tinta: #f0efec; --tinta-2: #c3c2b7; --tenue: #898781;
  --reticula: #2c2c2a; --eje: #383835; --borde: rgba(255,255,255,0.10);
  --aviso-fondo: #3a2c0a; --aviso-borde: #c98500; --aviso-tinta: #fde9b6; --vencido: #ff8a7a;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--plano); color: var(--tinta);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
.aviso { background: var(--aviso-fondo); color: var(--aviso-tinta); border-bottom: 2px solid var(--aviso-borde);
  padding: 10px 16px; font-weight: 600; text-align: center; }
main { max-width: 1120px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.6rem; margin: 8px 0 2px; }
h2 { font-size: 1.2rem; margin: 0 0 10px; }
h3 { font-size: 1rem; margin: 18px 0 8px; color: var(--tinta-2); }
section { background: var(--superficie); border: 1px solid var(--borde); border-radius: 10px; padding: 16px; margin: 16px 0; }
.sub { display: block; color: var(--tinta-2); font-size: 0.82rem; font-weight: 400; }
.nota { color: var(--tinta-2); font-size: 0.86rem; margin: 4px 0 10px; }
.vacio { color: var(--tinta-2); font-style: italic; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 12px; }
.kpi { border: 1px solid var(--borde); border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; }
.kpi-etiqueta { color: var(--tinta-2); font-size: 0.86rem; }
.kpi-valor { font-size: 1.9rem; font-weight: 600; }
.categorias { list-style: none; padding: 0; margin: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; }
.categoria { display: grid; grid-template-columns: auto 1fr auto; grid-template-rows: auto auto; column-gap: 10px; align-items: center;
  border: 1px solid var(--borde); border-radius: 8px; padding: 8px 10px; }
.categoria .insignia { grid-row: span 2; width: 30px; height: 30px; font-size: 1rem; }
.cat-nombre { font-size: 0.9rem; }
.cat-valor { font-size: 1.4rem; font-weight: 600; grid-row: span 2; }
.cat-parte { color: var(--tinta-2); font-size: 0.8rem; }
.insignia { display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; border-radius: 50%;
  font-weight: 700; font-size: 0.8rem; flex: none; box-shadow: 0 0 0 2px var(--superficie); }
.desplazable { overflow-x: auto; }
.tabla { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
.tabla th, .tabla td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--reticula); vertical-align: top; }
.tabla thead th { color: var(--tinta-2); font-weight: 600; border-bottom: 1px solid var(--eje); white-space: nowrap; }
.tabla tbody th { font-weight: 600; }
.tabla .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tabla thead th.num .insignia { margin-right: 4px; }
.tabla td.cat { white-space: nowrap; }
.tabla td.cat .insignia { margin-right: 6px; vertical-align: middle; }
.plazo.vencido { color: var(--vencido); font-weight: 600; }
.oculto { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.figura-mapa { margin: 0; }
svg.mapa { width: 100%; height: auto; display: block; background: var(--superficie); }
svg.mapa .marco { fill: none; stroke: var(--eje); stroke-width: 1; }
svg.mapa .reticula { stroke: var(--reticula); stroke-width: 1; }
svg.mapa .rotulo { fill: var(--tenue); font-size: 11px; }
svg.mapa .escala { stroke: var(--tinta-2); stroke-width: 2; stroke-linecap: round; }
svg.mapa .guia { stroke: var(--tenue); stroke-width: 1; }
svg.mapa .origen { fill: var(--tinta-2); }
svg.mapa .municipio { fill: var(--tinta-2); font-size: 11px; paint-order: stroke; stroke: var(--superficie); stroke-width: 3px; }
svg.mapa .marca { stroke: var(--superficie); stroke-width: 2; }
svg.mapa .letra { font-size: 10px; font-weight: 700; pointer-events: none; }
svg.mapa .punto { cursor: pointer; outline: none; }
svg.mapa .punto:hover .marca, svg.mapa .punto:focus .marca { stroke: var(--tinta); }
.leyenda { list-style: none; padding: 0; margin: 10px 0 4px; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.88rem; }
.leyenda li { display: flex; align-items: center; gap: 6px; }
#tooltip { position: fixed; z-index: 10; pointer-events: none; background: var(--superficie); color: var(--tinta);
  border: 1px solid var(--borde); border-radius: 8px; padding: 8px 10px; font-size: 0.85rem; max-width: 280px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.18); }
#tooltip strong { display: block; font-size: 0.95rem; }
#tooltip span { display: block; color: var(--tinta-2); }
footer { color: var(--tinta-2); font-size: 0.82rem; margin: 8px 0 24px; }
@media (max-width: 640px) { h1 { font-size: 1.3rem; } .kpi-valor { font-size: 1.5rem; } section { padding: 12px; } }
"""

_GUION = """
(function () {
  var tip = document.getElementById('tooltip');
  if (!tip) { return; }
  function linea(etiqueta, valor) {
    var s = document.createElement('span');
    s.textContent = etiqueta + ': ' + valor;
    return s;
  }
  function mostrar(g, x, y) {
    var d = g.dataset;
    tip.textContent = '';
    var fuerte = document.createElement('strong');
    fuerte.textContent = 'Categoría ' + d.categoria + ' · R ' + d.r;
    tip.appendChild(fuerte);
    var nombre = document.createElement('span');
    nombre.textContent = d.nombre + ' (' + d.municipio + ')';
    tip.appendChild(nombre);
    tip.appendChild(linea('Prioridad', d.prioridad));
    tip.appendChild(linea('Estado', d.estado));
    tip.hidden = false;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var left = Math.min(x + 14, window.innerWidth - w - 8);
    var top = y + 14 + h > window.innerHeight ? y - h - 14 : y + 14;
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }
  function ocultar() { tip.hidden = true; }
  var puntos = document.querySelectorAll('svg.mapa .punto');
  for (var i = 0; i < puntos.length; i++) {
    (function (g) {
      g.addEventListener('pointermove', function (ev) { mostrar(g, ev.clientX, ev.clientY); });
      g.addEventListener('pointerleave', ocultar);
      g.addEventListener('focus', function () { var r = g.getBoundingClientRect(); mostrar(g, r.right, r.top); });
      g.addEventListener('blur', ocultar);
    })(puntos[i]);
  }
})();
"""


def html_tablero(
    edificaciones: list[dict[str, Any]],
    cola: list[dict[str, Any]],
    ahora: str | datetime | None = None,
) -> str:
    """HTML autocontenido del tablero a partir de registros normalizados.

    ``edificaciones`` tiene las claves de :func:`normalizar_edificacion` y
    ``cola`` las de :func:`normalizar_cola`. ``ahora`` fija el instante con
    el que se marcan las revisiones vencidas (por defecto, el actual).
    """
    instante = _ahora(ahora)
    cola = ordenar_cola(list(cola))
    real = datetime.now().astimezone()
    if ahora is None:
        cuando = f"generado el {formato_fecha_hora(real)}"
    else:
        cuando = (
            f"estado al corte del {formato_fecha_hora(instante)} (instante fijado para la cola y los vencimientos; en la "
            f"campaña de laboratorio, reloj simulado) · generado el {formato_fecha_hora(real)} (hora real)"
        )
    partes = [
        "<!doctype html>",
        '<html lang="es">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Tablero territorial pre-CaRe</title>",
        f"<style>{_ESTILO}</style>",
        "</head>",
        "<body>",
        f'<div class="aviso" role="note" id="aviso-laboratorio">{_e(AVISO_LABORATORIO)}</div>',
        "<main>",
        "<h1>Tablero territorial</h1>",
        f'<p class="nota">Prototipo de laboratorio pre-CaRe {_e(VERSION_PROTOCOLO)} · {_e(cuando)} · '
        f"{len(edificaciones)} edificaciones con ficha.</p>",
        _seccion_resumen(edificaciones, cola),
        _seccion_mapa(edificaciones),
        _seccion_cola(cola, instante),
        _seccion_edificaciones(edificaciones),
        f'<footer><p>{_e(AVISO_LABORATORIO)}</p><p>pre-CaRe {_e(__version__)}. Las categorías usan colores de estado y siempre '
        "llevan su letra y su nombre. La decisión final la toma la autoridad competente.</p></footer>",
        "</main>",
        '<div id="tooltip" role="tooltip" hidden></div>',
        f"<script>{_GUION}</script>",
        "</body>",
        "</html>",
    ]
    return "\n".join(partes) + "\n"


def generar_tablero(conn: Any, ruta_html: Path | str, ahora: str | datetime | None = None) -> Path:
    """Escribe el tablero territorial de la plataforma ``conn`` en ``ruta_html``."""
    datos = datos_desde_plataforma(conn)
    ruta = Path(ruta_html)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(html_tablero(datos["edificaciones"], datos["cola"], ahora), encoding="utf-8", newline="\n")
    return ruta


__all__ = [
    "cola_desde_edificaciones",
    "colocar_rotulos",
    "datos_desde_plataforma",
    "desproyectar",
    "generar_tablero",
    "html_tablero",
    "marco_mapa",
    "normalizar_cola",
    "normalizar_edificacion",
    "ordenar_cola",
    "ordenar_edificaciones",
    "proyectar",
    "resumir",
    "separar_superpuestos",
    "svg_mapa",
]
