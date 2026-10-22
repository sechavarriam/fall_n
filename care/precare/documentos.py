# SPDX-License-Identifier: GPL-3.0-or-later
"""Documentos del prototipo: ficha técnica, informe para los ocupantes y aviso provisional.

Llena las plantillas propias de ``care/plantillas`` (``ficha.tex``,
``informe.tex`` y ``aviso.tex``), cuyos marcadores son nombres en mayúsculas
entre dobles ángulos, con los datos de la inspección y de su ``Resultado``, y
compila el PDF con XeLaTeX cuando está instalado (una sola pasada: las
plantillas no usan referencias cruzadas). Todo texto que viene de la captura
pasa por :func:`escapar_latex` y la sustitución se hace en una sola pasada, de
modo que un marcador escrito por el usuario no se reemplaza. Cada página de los
tres documentos lleva ``precare.AVISO_LABORATORIO`` en la cabecera.

Lo que el documento técnico (DT v1.3, §14.2.2 a §14.2.4) pide y se aplica aquí:

- la ficha técnica reúne identificación, tipología, R por piso y dirección,
  piso crítico, banda, nivel de réplicas, condiciones que prevalecen, daño no
  estructural, categoría, prioridad, causa, medida inmediata, alertas, estado
  de la revisión, firma (nombre y matrícula), versiones y huella de la entrada;
- el informe para los ocupantes (1 o 2 páginas, lenguaje claro) da la pérdida
  de capacidad en bandas (leve si R ≥ 0,80; moderada si 0,60 ≤ R < 0,80;
  importante si R < 0,60) con su incertidumbre. No califica la edificación con
  adjetivos de seguridad, no es un certificado de habitabilidad ni un concepto
  de vulnerabilidad NSR-10, no estima valores de reparación, no recomienda
  intervenciones de derribo y no incluye datos personales: no usa las
  observaciones de texto libre, ni las coordenadas, ni el identificador del
  evaluador, ni los nombres de las fotografías, y los textos libres que sí usa
  (nombre de la edificación, medida inmediata, concepto del revisor) pasan por
  :func:`precare.privacidad.depurar_texto`, como en la plataforma;
- el aviso provisional escrito (no ocupación o uso restringido) se emite solo
  para B, C o D mientras la revisión de segundo nivel está pendiente;
- toda ficha e informe del protocolo v0 se marcan como resultado provisional
  (DT: «cada ficha v0 se marca como provisional»), aparte del estado de la
  revisión de segundo nivel;
- tras la revisión de segundo nivel, la ficha muestra al revisor (nombre, rol,
  matrícula, fecha, categoría propuesta, discrepancia, plazo y concepto) y la
  resolución o justificación de cada alerta; si quien hizo la inspección no es
  ingeniero con matrícula, la firma el revisor.

Es un prototipo de laboratorio: los documentos no se han usado en campo y
las tablas no están calibradas para Colombia.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Iterable

from . import AVISO_LABORATORIO, __version__
from . import decision
from .formulario import TIPOS_NO_ESTRUCTURAL
from .modelo import (
    CATEGORIAS,
    CLASES,
    CONDICIONES_PREVALENTES,
    EPOCAS,
    NOMBRE_CATEGORIA,
    SISTEMAS,
    TIPOS_ELEMENTO,
    USOS,
    Inspeccion,
    Resultado,
    mas_restrictiva,
)
from .privacidad import depurar_texto
from .tablas import TablasCalibracion

DIRECTORIO_PLANTILLAS: Path = Path(__file__).resolve().parents[1] / "plantillas"
TIPOS_DOCUMENTO: tuple[str, ...] = ("ficha", "informe", "aviso")
TIEMPO_MAXIMO_COMPILACION_S: int = 180

# Bandas de pérdida de capacidad del informe para los ocupantes (DT §14.2.4).
UMBRAL_PERDIDA_LEVE: float = 0.80
"""R ≥ 0,80: pérdida leve."""
UMBRAL_PERDIDA_MODERADA: float = 0.60
"""0,60 ≤ R < 0,80: pérdida moderada; R < 0,60: pérdida importante."""
MARGEN_INCERTIDUMBRE_R: float = 0.05
"""Supuesto de laboratorio: a esta distancia de un borde, el informe advierte la banda vecina."""

# Colores de estado (bueno, advertencia, serio, crítico) para las categorías A a D;
# la letra y el nombre siempre acompañan al color.
COLOR_CATEGORIA: dict[str, str] = {"A": "#0ca30c", "B": "#fab219", "C": "#ec835a", "D": "#d03b3b"}
COLOR_SIN_CATEGORIA: str = "#898781"
TINTA: str = "#0b0b0b"
BLANCO: str = "#ffffff"

ROLES: dict[str, str] = {
    "evaluador": "Evaluador",
    "ingeniero": "Ingeniero",
    "revisor": "Revisor de segundo nivel",
}
SEVERIDAD: dict[str, str] = {"bloqueante": "Bloqueante", "advertencia": "Advertencia", "informativa": "Informativa"}
ORDEN_SEVERIDAD: dict[str, int] = {"bloqueante": 0, "advertencia": 1, "informativa": 2}
CAUSAS: dict[str, str] = {
    "R": "índice de capacidad residual R",
    "prevalente": "condición que prevalece sobre R",
    "no_estructural": "daño no estructural",
    "margen_tipologia": "margen para tipologías sin fragilidad propia",
    "revision_segundo_nivel": "concepto del revisor de segundo nivel",
}
CAUSA_CON_ARTICULO: dict[str, str] = {
    "R": "el índice de capacidad residual R",
    "prevalente": "una condición que prevalece sobre R",
    "no_estructural": "el daño no estructural",
    "margen_tipologia": "el margen para tipologías sin fragilidad propia",
    "revision_segundo_nivel": "el concepto del revisor de segundo nivel",
}
ESTADOS: dict[str, str] = {"en_revision": "en revisión de segundo nivel (provisional)", "emitida": "emitida"}
DESCRIPCION_CATEGORIA: dict[str, str] = {
    "A": "Ocupación normal; reparaciones menores.",
    "B": "Ocupación restringida; reparación o medida inmediata, y seguimiento.",
    "C": "Evacuación temporal y apuntalamiento; estudio detallado (si la causa es solo no estructural, basta la medida inmediata).",
    "D": "No ocupar; aislar; estudio de demolición o refuerzo.",
}
"""Texto de la categoría en la ficha técnica (DT §14.2.2); el informe usa su propia redacción."""

# Lenguaje claro para el informe y el aviso.
DANO_CLASE_LLANO: dict[str, str] = {
    "0": "sin daño visible",
    "I": "fisuras muy finas",
    "II": "fisuras visibles",
    "III": "grietas anchas o desprendimientos locales",
    "IV": "daño grave: grietas muy anchas o refuerzo a la vista",
    "V": "daño muy grave: aplastamiento, pandeo o deformación vertical",
}
CONDICION_LLANA: dict[str, str] = {
    "inclinacion": "la edificación o alguno de sus pisos está inclinado",
    "cimentacion_terreno": "hay asentamientos, daño en la cimentación o el terreno es inestable",
    "escaleras_salidas": "hay daño grave en escaleras o salidas",
    "vecina_puede_caer": "una edificación vecina puede caer sobre esta",
    "fuera_del_plano": "hay muros que cargan y pueden volcarse hacia afuera",
    "colapso_parcial": "hay un colapso total o parcial",
}
USO_LLANO: dict[str, str] = {
    "educativa": "sede educativa",
    "salud": "centro de salud",
    "publica": "edificio público",
    "vivienda": "vivienda",
    "comercio": "comercio u oficinas",
    "otro": "otro uso",
}
SISTEMA_LLANO: dict[str, str] = {
    "acero": "acero",
    "madera": "madera",
    "bahareque": "bahareque",
    "tierra": "tapia pisada o adobe",
}
ELEMENTO_LLANO: dict[str, str] = {
    "columna_ductil": "columnas",
    "columna_fragil": "columnas",
    "columna_con_aletas": "columnas",
    "muro_sin_columnas": "muros de concreto",
    "muro_con_columnas": "muros de concreto",
    "muro_relleno": "muros de relleno",
    "muro_mamposteria": "muros de mampostería",
    "elemento_acero": "columnas, arriostramientos o conexiones de acero",
    "panel_madera": "paneles de madera o bahareque",
    "muro_tierra": "muros de tapia o adobe",
    "nudo": "nudos",
}
"""Nombre en plural y en lenguaje claro de cada tipo de elemento (informe)."""
PROTOCOLOS_VALIDADOS: tuple[str, ...] = ()
"""Versiones del protocolo validadas (v1 en adelante): ninguna en el laboratorio, así que todo resultado es provisional."""
MESES: tuple[str, ...] = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)

_MARCADOR = re.compile(r"<<([A-Z][A-Z0-9_]*)>>")


# ---------------------------------------------------------------------------
# Escape y formatos
# ---------------------------------------------------------------------------

_REEMPLAZOS_LATEX: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "[": "{[}",
    "]": "{]}",
    '"': r"\textquotedbl{}",
    "'": r"\textquotesingle{}",
    "`": r"\textasciigrave{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}


def escapar_latex(texto: Any, saltos: bool = False) -> str:
    """Escapa un texto para insertarlo literalmente en un documento XeLaTeX.

    Escapa los caracteres especiales (``\\ { } $ & # % _ ^ ~``), los corchetes
    (para que no se lean como argumento opcional), las comillas, los ángulos y
    la barra vertical, y rompe ``--`` para que no se convierta en raya. Las
    tildes y la eñe se conservan tal cual (XeLaTeX lee UTF-8; el texto se
    normaliza a NFC). Los saltos de línea se vuelven espacios, o ``\\newline``
    si ``saltos`` es verdadero; los demás caracteres de control se eliminan.
    ``None`` da la cadena vacía.
    """
    if texto is None:
        return ""
    s = unicodedata.normalize("NFC", str(texto)).replace("\r\n", "\n").replace("\r", "\n")
    if saltos:
        s = re.sub(r"\n\s*\n+", "\n", s.strip())
    partes: list[str] = []
    for ch in s:
        if ch in _REEMPLAZOS_LATEX:
            partes.append(_REEMPLAZOS_LATEX[ch])
        elif ch == "\n":
            partes.append(r"\newline{}" if saltos else " ")
        elif ch in "\t\f\v":
            partes.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            partes.append(ch)
    salida = "".join(partes)
    while "--" in salida:
        salida = salida.replace("--", "-{}-")
    return salida


def formato_decimal(valor: float | None, decimales: int = 3) -> str:
    """Número con coma decimal (``0,750``); ``None`` da una raya."""
    if valor is None:
        return "—"
    return f"{valor:.{decimales}f}".replace(".", ",")


def formato_numero(valor: float | None) -> str:
    """Número sin ceros sobrantes y con coma decimal (``6``, ``7,5``)."""
    if valor is None:
        return "—"
    if float(valor).is_integer():
        return str(int(valor))
    return f"{valor:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def formato_porcentaje(fraccion: float) -> str:
    """Porcentaje entero con espacio fino no separable (``20 %``)."""
    return f"{round(fraccion * 100):d}\u00a0%"


def formato_coordenadas(lat: float | None, lon: float | None) -> str:
    if lat is None or lon is None:
        return "sin coordenadas"
    ns = "N" if lat >= 0 else "S"
    eo = "E" if lon >= 0 else "O"
    return f"{formato_decimal(abs(lat), 5)}° {ns}; {formato_decimal(abs(lon), 5)}° {eo}"


def fecha_larga(fecha_iso: str) -> str:
    """``2026-10-21`` → ``21 de octubre de 2026``; si no se reconoce, la devuelve igual."""
    try:
        d = datetime.strptime(str(fecha_iso)[:10], "%Y-%m-%d")
    except ValueError:
        return str(fecha_iso)
    return f"{d.day} de {MESES[d.month - 1]} de {d.year}"


def leer_fecha_hora(texto: str | None) -> datetime | None:
    """Lee una fecha u hora ISO 8601 (acepta ``Z``); ``None`` si no se puede."""
    if not texto:
        return None
    try:
        return datetime.fromisoformat(str(texto).strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def formato_fecha_hora(dt: datetime) -> str:
    texto = dt.strftime("%Y-%m-%d %H:%M")
    if dt.tzinfo is not None:
        desfase = dt.utcoffset() or timedelta(0)
        minutos = int(desfase.total_seconds() // 60)
        signo = "+" if minutos >= 0 else "-"
        minutos = abs(minutos)
        texto += f" (UTC{signo}{minutos // 60:02d}:{minutos % 60:02d})"
    return texto


def plazo_revision_horas(tablas: TablasCalibracion) -> float:
    return float(tablas.parametros.get("revision_segundo_nivel", {}).get("plazo_horas", 24))


def vencimiento_revision(resultado: Resultado, tablas: TablasCalibracion) -> datetime | None:
    """Hora límite de la revisión de segundo nivel (``calculado_en`` + plazo)."""
    inicio = leer_fecha_hora(resultado.calculado_en)
    if inicio is None:
        return None
    return inicio + timedelta(hours=plazo_revision_horas(tablas))


def _luminancia(color_hex: str) -> float:
    h = color_hex.lstrip("#")
    canales = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lineales = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in canales]
    return 0.2126 * lineales[0] + 0.7152 * lineales[1] + 0.0722 * lineales[2]


def contraste(color_a: str, color_b: str) -> float:
    """Razón de contraste WCAG entre dos colores hexadecimales."""
    la, lb = sorted((_luminancia(color_a), _luminancia(color_b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def color_texto_sobre(fondo: str) -> str:
    """Tinta o blanco, el que más contraste tenga sobre ``fondo``."""
    return TINTA if contraste(fondo, TINTA) >= contraste(fondo, BLANCO) else BLANCO


def sha256_archivo(ruta: Path | str) -> str:
    h = hashlib.sha256()
    with Path(ruta).open("rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 16), b""):
            h.update(bloque)
    return h.hexdigest()


def nombre_archivo_seguro(texto: str) -> str:
    """Convierte un identificador en un nombre de archivo ASCII sin espacios."""
    base = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return base[:80] or "sin_id"


# ---------------------------------------------------------------------------
# Bandas de pérdida de capacidad (informe para los ocupantes)
# ---------------------------------------------------------------------------


def banda_perdida(r: float | None) -> str | None:
    """Banda de pérdida de capacidad: ``leve`` (R ≥ 0,80), ``moderada`` (0,60 ≤ R < 0,80)
    o ``importante`` (R < 0,60); ``None`` si no hay R."""
    if r is None:
        return None
    if r >= UMBRAL_PERDIDA_LEVE:
        return "leve"
    if r >= UMBRAL_PERDIDA_MODERADA:
        return "moderada"
    return "importante"


def banda_perdida_vecina(r: float | None) -> str | None:
    """Banda contigua cuando R está a ``MARGEN_INCERTIDUMBRE_R`` o menos de un borde."""
    if r is None:
        return None
    propia = banda_perdida(r)
    tolerancia = MARGEN_INCERTIDUMBRE_R + 1e-9
    if propia == "leve" and r - UMBRAL_PERDIDA_LEVE <= tolerancia:
        return "moderada"
    if propia == "moderada":
        if UMBRAL_PERDIDA_LEVE - r <= tolerancia:
            return "leve"
        if r - UMBRAL_PERDIDA_MODERADA <= tolerancia:
            return "importante"
    if propia == "importante" and UMBRAL_PERDIDA_MODERADA - r <= tolerancia:
        return "moderada"
    return None


def rango_perdida(banda: str | None) -> str:
    """Rango de la pérdida de capacidad de una banda, en porcentaje de la capacidad original."""
    leve = formato_porcentaje(1.0 - UMBRAL_PERDIDA_LEVE)
    moderada = formato_porcentaje(1.0 - UMBRAL_PERDIDA_MODERADA)
    if banda == "leve":
        return f"hasta un {leve} de la capacidad original"
    if banda == "moderada":
        return f"entre un {leve} y un {moderada} de la capacidad original"
    if banda == "importante":
        return f"más de un {moderada} de la capacidad original"
    return "no estimada"


def texto_incertidumbre(r: float | None) -> str:
    """Incertidumbre de la banda en lenguaje claro (texto sin escapar)."""
    if r is None:
        return (
            "Con los elementos registrados no fue posible estimar la pérdida de capacidad; "
            "por precaución, la categoría es como mínimo C."
        )
    texto = (
        "Es una estimación aproximada: se basa en una inspección visual y en tablas de "
        "laboratorio que aún no están calibradas para Colombia."
    )
    vecina = banda_perdida_vecina(r)
    if vecina is not None:
        texto += f" El valor está cerca del límite con la banda «{vecina}», así que también podría corresponder a ella."
    return texto


# ---------------------------------------------------------------------------
# Aviso provisional
# ---------------------------------------------------------------------------


def aviso_corresponde(resultado: Resultado, tablas: TablasCalibracion) -> bool:
    """El aviso provisional se emite solo si el resultado lo pide, la revisión de
    segundo nivel está pendiente y la categoría está entre las del parámetro
    ``aviso_provisional`` (B, C o D en v0-lab)."""
    categorias = tablas.parametros.get("aviso_provisional", {}).get("categorias", ["B", "C", "D"])
    return bool(resultado.aviso_provisional) and resultado.estado == "en_revision" and resultado.categoria in categorias


# ---------------------------------------------------------------------------
# Plantillas
# ---------------------------------------------------------------------------


def cargar_plantilla(tipo: str) -> str:
    if tipo not in TIPOS_DOCUMENTO:
        raise ValueError(f"Tipo de documento desconocido: {tipo!r}")
    return (DIRECTORIO_PLANTILLAS / f"{tipo}.tex").read_text(encoding="utf-8")


def marcadores(plantilla: str) -> set[str]:
    """Nombres de los marcadores que usa una plantilla."""
    return {m.group(1) for m in _MARCADOR.finditer(plantilla)}


def rellenar_plantilla(plantilla: str, valores: dict[str, str]) -> str:
    """Reemplaza los marcadores en una sola pasada; falla si falta alguno."""
    faltan = sorted(marcadores(plantilla) - set(valores))
    if faltan:
        raise KeyError(f"Faltan valores para los marcadores: {', '.join(faltan)}")
    return _MARCADOR.sub(lambda m: valores[m.group(1)], plantilla)


# ---------------------------------------------------------------------------
# Fragmentos LaTeX
# ---------------------------------------------------------------------------


def _campo(obj: Any, nombre: str, defecto: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(nombre, defecto)
    return getattr(obj, nombre, defecto)


def _si_no(valor: bool) -> str:
    return "sí" if valor else "no"


def _lista(items: Iterable[str]) -> str:
    """``itemize`` con fragmentos ya escapados."""
    items = [i for i in items if i]
    if not items:
        return ""
    return "\\begin{itemize}\n" + "\n".join(f"\\item {i}" for i in items) + "\n\\end{itemize}\n"


def _vacio(texto: str) -> str:
    return "{\\color{tinta2}" + escapar_latex(texto) + "}\\par\n"


def _libre(texto: Any, saltos: bool = False) -> str:
    """Texto libre de la captura o del revisor: depurado de datos personales y escapado."""
    return escapar_latex(depurar_texto("" if texto is None else str(texto)), saltos=saltos)


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _enumerar(partes: list[str]) -> str:
    """«a», «a y b», «a, b y c»."""
    partes = [p for p in partes if p]
    if len(partes) <= 1:
        return "".join(partes)
    return ", ".join(partes[:-1]) + " y " + partes[-1]


def resultado_provisional(resultado: Resultado) -> bool:
    """El resultado es provisional mientras el protocolo no esté validado (DT: toda ficha v0 es provisional)."""
    return str(resultado.version_protocolo) not in PROTOCOLOS_VALIDADOS


def texto_provisional(resultado: Resultado) -> str:
    """Texto corto de la marca de resultado provisional (sin escapar)."""
    if resultado_provisional(resultado):
        return f"provisional: protocolo {resultado.version_protocolo} sin validar (toda ficha v0 es provisional)"
    return f"validado (protocolo {resultado.version_protocolo})"


def categoria_de_vuelta(resultado: Resultado) -> str:
    """Categoría a la que vuelve la edificación cuando se aplica la medida no estructural: la de R y las prevalentes."""
    return mas_restrictiva(resultado.categoria_r, resultado.categoria_prevalentes) or "A"


def medidas_no_estructurales(inspeccion: Inspeccion, tablas: TablasCalibracion) -> str:
    """Medidas por el daño no estructural registrado (sin escapar ni depurar), o cadena vacía."""
    try:
        _, medida = decision.categoria_no_estructural(inspeccion.no_estructural, tablas)
    except ValueError:
        return ""
    return medida.strip()


def tipos_en_lenguaje_claro(inspeccion: Inspeccion, solo_en_r: bool = False) -> str:
    """Los tipos de elemento registrados en plural y en lenguaje claro: «columnas, muros de concreto y nudos»."""
    vistos: list[str] = []
    for e in inspeccion.elementos:
        if solo_en_r and e.tipo == "nudo":
            continue
        nombre = ELEMENTO_LLANO.get(e.tipo, TIPOS_ELEMENTO.get(e.tipo, e.tipo).lower())
        if nombre not in vistos:
            vistos.append(nombre)
    return _enumerar(vistos)


def _comprobar_emision(resultado: Resultado, revision: Any) -> None:
    """Una ficha con alertas bloqueantes solo se emite con la revisión de segundo nivel que las resuelve."""
    bloqueantes = [a for a in resultado.alertas if _campo(a, "severidad") == "bloqueante"]
    if resultado.estado == "emitida" and bloqueantes and not revision:
        raise ValueError(
            "La ficha tiene alertas bloqueantes y está emitida sin la revisión de segundo nivel que las resuelve: "
            "pase revision= con el registro de revision.aplicar_concepto"
        )


def _verificar(inspeccion: Inspeccion, resultado: Resultado) -> None:
    if resultado.inspeccion_id != inspeccion.id:
        raise ValueError(
            f"El resultado es de la inspección {resultado.inspeccion_id!r} y no de {inspeccion.id!r}"
        )
    if resultado.categoria not in CATEGORIAS:
        raise ValueError(f"Categoría inválida en el resultado: {resultado.categoria!r}")


def _texto_banda_jbdpa(banda: str, tablas: TablasCalibracion) -> str:
    u = tablas.parametros["umbrales_banda"]

    def f(x: float) -> str:
        return formato_decimal(x, 2)

    rangos = {
        "leve": f"R ≥ {f(u['leve'])}",
        "ligero": f"{f(u['ligero'])} ≤ R < {f(u['leve'])}",
        "moderado": f"{f(u['moderado'])} ≤ R < {f(u['ligero'])}",
        "severo": f"0 < R < {f(u['moderado'])}",
        "colapso": "R = 0",
    }
    if banda == "sin_r":
        return "sin R (no hay elementos con peso)"
    if banda in rangos:
        return f"{banda} ({rangos[banda]})"
    return str(banda)


def _tabla_r(resultado: Resultado, tablas: TablasCalibracion) -> str:
    filas = sorted(resultado.r_por_piso, key=lambda p: (_campo(p, "piso"), str(_campo(p, "direccion"))))
    if not filas:
        return _vacio("No hay elementos con peso para calcular R.")
    lineas = [
        "\\begin{longtable}{@{}M{12mm}M{18mm}M{20mm}M{16mm}M{16mm}P{46mm}P{26mm}@{}}",
        "\\toprule",
        "\\textbf{Piso} & \\textbf{Dirección} & \\textbf{Elementos} & \\textbf{ΣQ} & \\textbf{R} & \\textbf{Banda} & \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for p in filas:
        piso, direccion, r = _campo(p, "piso"), _campo(p, "direccion"), _campo(p, "r")
        critico = piso == resultado.piso_critico and direccion == resultado.direccion_critica
        celdas = [
            escapar_latex(piso),
            escapar_latex(direccion),
            escapar_latex(_campo(p, "n_elementos")),
            escapar_latex(formato_numero(_campo(p, "q_total"))),
            escapar_latex(formato_decimal(r)),
            escapar_latex(tablas.banda(r)) if r is not None else "—",
            "\\textbf{piso crítico}" if critico else "",
        ]
        if critico:
            celdas = [f"\\textbf{{{c}}}" if c and i < 6 else c for i, c in enumerate(celdas)]
        lineas.append(" & ".join(celdas) + " \\\\")
    lineas += ["\\bottomrule", "\\end{longtable}"]
    return "\n".join(lineas) + "\n"


def _tabla_resumen_elementos(inspeccion: Inspeccion) -> str:
    if not inspeccion.elementos:
        return _vacio("No se registraron elementos estructurales.")
    grupos: dict[tuple[int, str], Counter] = {}
    for e in inspeccion.elementos:
        grupos.setdefault((e.piso, e.direccion), Counter())[e.clase] += 1
    cab = " & ".join(f"\\textbf{{{c}}}" for c in CLASES)
    lineas = [
        "\\begin{longtable}{@{}M{12mm}M{18mm}" + "M{12mm}" * len(CLASES) + "M{14mm}@{}}",
        "\\toprule",
        f"\\textbf{{Piso}} & \\textbf{{Dirección}} & {cab} & \\textbf{{Total}} \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for (piso, direccion), conteo in sorted(grupos.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        valores = " & ".join(str(conteo.get(c, 0)) for c in CLASES)
        lineas.append(f"{escapar_latex(piso)} & {escapar_latex(direccion)} & {valores} & {sum(conteo.values())} \\\\")
    lineas += ["\\bottomrule", "\\end{longtable}"]
    return "\n".join(lineas) + "\n"


def _tabla_elementos_danados(inspeccion: Inspeccion) -> str:
    danados = [e for e in inspeccion.elementos if e.clase in ("III", "IV", "V")]
    if not danados:
        return _vacio("Ningún elemento con clase de daño III o mayor.")
    lineas = [
        "\\begin{longtable}{@{}P{20mm}M{10mm}M{12mm}P{50mm}M{12mm}M{12mm}P{\\dimexpr\\linewidth-116mm-12\\tabcolsep\\relax}@{}}",
        "\\toprule",
        "\\textbf{Elemento} & \\textbf{Piso} & \\textbf{Dir.} & \\textbf{Tipo} & \\textbf{Clase} & \\textbf{Fotos} & \\textbf{Observaciones} \\\\",
        "\\midrule",
        "\\endhead",
    ]
    orden = {c: i for i, c in enumerate(CLASES)}
    for e in sorted(danados, key=lambda x: (-orden[x.clase], x.piso, x.direccion, x.id)):
        lineas.append(
            " & ".join(
                [
                    escapar_latex(e.id),
                    escapar_latex(e.piso),
                    escapar_latex(e.direccion),
                    escapar_latex(TIPOS_ELEMENTO.get(e.tipo, e.tipo)),
                    escapar_latex(e.clase),
                    str(len(e.fotos)),
                    escapar_latex(e.observaciones) or "—",
                ]
            )
            + " \\\\"
        )
    lineas += ["\\bottomrule", "\\end{longtable}"]
    return "\\needspace{5\\baselineskip}\\textbf{Elementos con clase de daño III o mayor}\\par\n" + "\n".join(lineas) + "\n"


def _tabla_prevalentes(inspeccion: Inspeccion) -> str:
    if not inspeccion.prevalentes:
        return _vacio("No se registraron condiciones que prevalecen.")
    lineas = [
        "\\begin{longtable}{@{}P{62mm}M{18mm}P{\\dimexpr\\linewidth-94mm-6\\tabcolsep\\relax}M{14mm}@{}}",
        "\\toprule",
        "\\textbf{Condición} & \\textbf{Categoría} & \\textbf{Descripción} & \\textbf{Fotos} \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for c in inspeccion.prevalentes:
        etiqueta = CONDICIONES_PREVALENTES.get(c.codigo, c.codigo)
        lineas.append(
            " & ".join(
                [
                    escapar_latex(etiqueta) + f" ({escapar_latex(c.codigo)})",
                    escapar_latex(c.categoria),
                    escapar_latex(c.descripcion) or "—",
                    str(len(c.fotos)),
                ]
            )
            + " \\\\"
        )
    lineas += ["\\bottomrule", "\\end{longtable}"]
    return "\n".join(lineas) + "\n"


def _bloque_no_estructural(inspeccion: Inspeccion) -> str:
    ne = inspeccion.no_estructural
    filas = [
        ("Nivel global", ne.nivel),
        ("Riesgo de caída", _si_no(ne.riesgo_caida)),
        ("Área de caída aislable y salidas libres", _si_no(ne.area_aislable)),
        ("Fuga de gas o riesgo eléctrico", _si_no(ne.gas_o_electrico)),
        ("Pérdida de servicios básicos", _si_no(ne.perdida_servicios)),
        ("Fotografías generales", str(len(ne.fotos))),
    ]
    lineas = ["\\begin{tabularx}{\\textwidth}{@{}P{62mm}Q@{}}"]
    for etiqueta, valor in filas:
        lineas.append(f"\\campo{{{escapar_latex(etiqueta)}}} & {escapar_latex(valor)} \\\\")
    lineas.append("\\end{tabularx}")
    bloque = "\n".join(lineas) + "\n"
    if ne.elementos:
        items = []
        for el in ne.elementos:
            texto = f"{TIPOS_NO_ESTRUCTURAL.get(el.tipo, el.tipo.replace('_', ' '))}: daño {el.nivel}"
            if el.riesgo_caida:
                texto += ", con riesgo de caída"
            texto += f" ({_plural(len(el.fotos), 'foto', 'fotos')})"
            items.append(escapar_latex(texto))
        bloque += "\\textbf{Elementos no estructurales registrados}\n" + _lista(items)
    return bloque


def _resolucion_de(revision: Any, codigo: str, ya_usadas: Counter) -> str | None:
    """Resolución registrada en la revisión para la siguiente alerta de ese código."""
    if not revision:
        return None
    candidatas = [a for a in (_campo(revision, "alertas") or []) if _campo(a, "codigo") == codigo]
    i = ya_usadas[codigo]
    ya_usadas[codigo] += 1
    return _campo(candidatas[i], "resolucion") if i < len(candidatas) else None


def _tabla_alertas(resultado: Resultado, revision: Any = None) -> str:
    if not resultado.alertas:
        return _vacio("Sin alertas de coherencia.")
    alertas = sorted(
        resultado.alertas,
        key=lambda a: (ORDEN_SEVERIDAD.get(_campo(a, "severidad"), 9), str(_campo(a, "codigo"))),
    )
    lineas = [
        "\\begin{longtable}{@{}P{24mm}P{\\dimexpr\\linewidth-24mm-2\\tabcolsep\\relax}@{}}",
        "\\toprule",
        "\\textbf{Severidad} & \\textbf{Alerta} \\\\",
        "\\midrule",
        "\\endhead",
    ]
    usadas: Counter = Counter()
    from .revision import JUSTIFICACION_INFORMATIVA

    for a in alertas:
        severidad = _campo(a, "severidad", "")
        codigo = _campo(a, "codigo", "")
        texto = _libre(_campo(a, "mensaje", ""))
        detalle = "Código: \\texttt{" + escapar_latex(codigo) + "}"
        if _campo(a, "referencia"):
            detalle += " · Referencia: " + _libre(_campo(a, "referencia"))
        resolucion = _resolucion_de(revision, codigo, usadas)
        if resolucion is None and resultado.estado == "emitida" and severidad == "informativa":
            resolucion = JUSTIFICACION_INFORMATIVA
        if resolucion:
            detalle += "\\newline{}Resolución: " + _libre(resolucion)
        lineas.append(
            f"{escapar_latex(SEVERIDAD.get(severidad, severidad))} & {texto}\\newline{{\\small\\color{{tinta2}}{detalle}}} \\\\"
        )
    lineas += ["\\bottomrule", "\\end{longtable}"]
    if resultado.estado == "en_revision":
        nota = "Cada alerta se resuelve o se justifica antes de la firma."
        if any(_campo(a, "severidad") == "bloqueante" for a in resultado.alertas):
            nota += " La ficha tiene alertas bloqueantes: no puede firmarse mientras no se resuelvan en la revisión de segundo nivel."
    elif revision:
        nota = "Las alertas quedaron resueltas o justificadas en la revisión de segundo nivel (sección 8) antes de la firma."
    else:
        nota = "Las alertas de esta ficha son informativas: quedan registradas y justificadas arriba antes de la firma."
    return "\n".join(lineas) + "\n" + escapar_latex(nota) + "\\par\n"


def _texto_revision(resultado: Resultado, tablas: TablasCalibracion, revision: Any = None) -> str:
    horas = formato_numero(plazo_revision_horas(tablas))
    vence = vencimiento_revision(resultado, tablas)
    vence_txt = formato_fecha_hora(vence) if vence else f"{horas} h desde el cálculo"
    if resultado.requiere_segundo_nivel and resultado.estado == "en_revision":
        texto = (
            f"Requiere revisión de segundo nivel: sí. Estado: pendiente. Plazo máximo: {horas} h "
            f"desde el cálculo (vence el {vence_txt}). Prevalece la categoría más restrictiva entre "
            "la del evaluador y la del revisor."
        )
    elif resultado.requiere_segundo_nivel and revision:
        texto = "Requiere revisión de segundo nivel: sí. Estado: revisión registrada en la plataforma; ficha emitida."
    elif resultado.requiere_segundo_nivel:
        texto = (
            "Requiere revisión de segundo nivel: sí. Estado: ficha emitida; los datos de la revisión están en la "
            "plataforma y no se pasaron a este documento."
        )
    else:
        texto = "Requiere revisión de segundo nivel: no, según la regla de la versión de las tablas. Estado: ficha emitida."
    if aviso_corresponde(resultado, tablas):
        tipo = "uso restringido" if resultado.categoria == "B" else "no ocupación"
        texto += f" Aviso provisional: sí, de {tipo}, mientras la revisión está pendiente."
    else:
        texto += " Aviso provisional: no."
    salida = escapar_latex(texto) + "\\par\n"
    if revision:
        salida += _bloque_revisor(revision, plazo_revision_horas(tablas))
    return salida


def _bloque_revisor(revision: Any, plazo_horas: float) -> str:
    """Concepto del revisor de segundo nivel adjunto a la ficha (DT, Tabla 28)."""
    rol = str(_campo(revision, "revisor_rol", "") or "")
    filas = [
        ("Revisor(a) de segundo nivel", _campo(revision, "revisor_nombre", "") or _campo(revision, "revisor_id", "")),
        ("Rol", ROLES.get(rol, rol) or "—"),
        ("Matrícula profesional", _campo(revision, "revisor_matricula", "") or "—"),
        ("Entidad", _campo(revision, "revisor_entidad", "") or "—"),
        ("Fecha de la revisión", _campo(revision, "fecha", "")),
        ("Categoría del evaluador", _campo(revision, "categoria_evaluador", "")),
        ("Categoría propuesta por el revisor", _campo(revision, "categoria_revisor", "")),
        ("Categoría final (la más restrictiva)", _campo(revision, "categoria_final", "")),
        ("Discrepancia", _si_no(bool(_campo(revision, "discrepancia", False)))),
        (f"Dentro del plazo de {formato_numero(plazo_horas)} h", _si_no(bool(_campo(revision, "dentro_de_plazo", False)))),
        ("Firma la ficha el revisor", _si_no(bool(_campo(revision, "firma_revisor", False)))),
    ]
    lineas = ["\\begin{tabularx}{\\textwidth}{@{}P{62mm}Q@{}}"]
    for etiqueta, valor in filas:
        lineas.append(f"\\campo{{{escapar_latex(etiqueta)}}} & {_libre(valor)} \\\\")
    lineas.append("\\end{tabularx}")
    concepto = _libre(_campo(revision, "concepto", ""), saltos=True) or "—"
    return "\n".join(lineas) + "\n\\textbf{Concepto escrito del revisor:} " + concepto + "\\par\n"


def _marca_provisional(resultado: Resultado, tablas: TablasCalibracion) -> str:
    if resultado.estado != "en_revision":
        return ""
    horas = formato_numero(plazo_revision_horas(tablas))
    vence = vencimiento_revision(resultado, tablas)
    texto = f"PROVISIONAL: pendiente de la revisión de segundo nivel (plazo máximo {horas} h"
    texto += f", hasta el {formato_fecha_hora(vence)})." if vence else ")."
    return (
        "\\par\\vspace{4pt}{\\setlength{\\fboxsep}{4pt}\\colorbox{provisional}{\\parbox{\\dimexpr\\textwidth-2\\fboxsep\\relax}"
        "{\\bfseries " + escapar_latex(texto) + "}}}\\par\n"
    )


def _explicacion(resultado: Resultado, revision: Any = None) -> str:
    """Pasos de la regla; tras la revisión, el cálculo del motor y la revisión van por separado."""
    if not resultado.explicacion:
        return _vacio("Sin pasos registrados.")
    pasos = [_libre(p) for p in resultado.explicacion]
    if not revision or len(pasos) < 2:
        return _lista(pasos)
    cat_ev = _campo(revision, "categoria_evaluador", "")
    return (
        escapar_latex(f"Cálculo del motor (categoría del evaluador: {cat_ev}):") + "\\par\n" + _lista(pasos[:-1])
        + escapar_latex("Revisión de segundo nivel (prevalece sobre lo anterior):") + "\\par\n" + _lista(pasos[-1:])
    )


def _firmante(inspeccion: Inspeccion, revision: Any) -> dict[str, str]:
    """Quién firma la ficha: el evaluador o, si este no es ingeniero con matrícula, el revisor de segundo nivel."""
    ev = inspeccion.evaluador
    if revision and _campo(revision, "firma_revisor", False):
        rol = str(_campo(revision, "revisor_rol", "") or "revisor")
        return {
            "nombre": _campo(revision, "revisor_nombre", "") or _campo(revision, "revisor_id", ""),
            "matricula": _campo(revision, "revisor_matricula", "") or "no registrada",
            "rol": f"{ROLES.get(rol, rol)} (firma tras la revisión de segundo nivel)",
            "entidad": _campo(revision, "revisor_entidad", "") or "—",
        }
    return {
        "nombre": ev.nombre,
        "matricula": ev.matricula or "no registrada",
        "rol": ROLES.get(ev.rol, ev.rol),
        "entidad": ev.entidad or "—",
    }


def _valores_comunes(
    inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion, revision: Any = None
) -> dict[str, str]:
    _verificar(inspeccion, resultado)
    _comprobar_emision(resultado, revision)
    e = inspeccion.edificacion
    cat = resultado.categoria
    color = COLOR_CATEGORIA.get(cat, COLOR_SIN_CATEGORIA)
    vence = vencimiento_revision(resultado, tablas)
    firma = _firmante(inspeccion, revision)
    return {
        "AVISO_LABORATORIO": escapar_latex(AVISO_LABORATORIO),
        "CATEGORIA": escapar_latex(cat),
        "NOMBRE_CATEGORIA": escapar_latex(NOMBRE_CATEGORIA[cat]),
        "COLOR_CATEGORIA": color.lstrip("#").upper(),
        "COLOR_TEXTO_CATEGORIA": color_texto_sobre(color).lstrip("#").upper(),
        "INSPECCION_ID": escapar_latex(inspeccion.id),
        "EDIFICACION_ID": escapar_latex(e.id),
        "EDIFICACION_NOMBRE": _libre(e.nombre),
        "MUNICIPIO": escapar_latex(e.municipio),
        "DEPARTAMENTO": escapar_latex(e.departamento),
        "FECHA_INSPECCION": escapar_latex(inspeccion.fecha),
        "FECHA_LARGA": escapar_latex(fecha_larga(inspeccion.fecha)),
        "VERSION_PROTOCOLO": escapar_latex(resultado.version_protocolo),
        "VERSION_TABLAS": escapar_latex(resultado.version_tablas),
        "FIRMA_NOMBRE": escapar_latex(firma["nombre"]),
        "FIRMA_MATRICULA": escapar_latex(firma["matricula"]),
        "FIRMA_ROL": escapar_latex(firma["rol"]),
        "FIRMA_ENTIDAD": escapar_latex(firma["entidad"]),
        "RESULTADO_PROVISIONAL": escapar_latex(texto_provisional(resultado)),
        "MARCA_PROVISIONAL": _marca_provisional(resultado, tablas),
        "PLAZO_HORAS": escapar_latex(formato_numero(plazo_revision_horas(tablas))),
        "VENCE_REVISION": escapar_latex(formato_fecha_hora(vence) if vence else "plazo contado desde el cálculo"),
    }


# ---------------------------------------------------------------------------
# Valores de cada documento
# ---------------------------------------------------------------------------


def _texto_medida_ficha(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> str:
    """Campo «Medida inmediata» de la ficha (ya escapado)."""
    medida = resultado.medida_inmediata.strip() if resultado.causa == "no_estructural" else ""
    if medida:
        texto = _libre(medida, saltos=True)
        if "vuelve a" not in medida:
            vuelta = categoria_de_vuelta(resultado)
            texto += "\\newline{}" + escapar_latex(
                f"Aplicada y verificada la medida, la categoría vuelve a {vuelta} ({NOMBRE_CATEGORIA[vuelta]}). "
                f"La vuelta a la categoría {vuelta} no es automática: se verifica y se cierra en la plataforma."
            )
        return texto
    medidas = medidas_no_estructurales(inspeccion, tablas) if resultado.categoria_no_estructural else ""
    if medidas:
        return escapar_latex(
            f"La categoría final la fija {CAUSA_CON_ARTICULO.get(resultado.causa, resultado.causa)}; el daño no estructural "
            f"(categoría {resultado.categoria_no_estructural}) exige además estas medidas, que no bastan por sí solas "
            "para volver a ocupar la edificación: "
        ) + _libre(medidas, saltos=True)
    if resultado.causa == "no_estructural":
        return escapar_latex("La medida inmediata ya no basta para volver a ocupar la edificación.")
    return escapar_latex("No aplica: no se registró daño no estructural que fije una categoría.")


def _nota_firma(inspeccion: Inspeccion, resultado: Resultado, revision: Any) -> str:
    """Quién hizo la inspección y quién firma, cuando no es la misma persona o falta la revisión (ya escapado)."""
    ev = inspeccion.evaluador
    sin_matricula = any(_campo(a, "codigo") == "ingeniero_sin_matricula" for a in resultado.alertas)
    if revision and _campo(revision, "firma_revisor", False):
        texto = (
            f"Hizo la inspección {ev.nombre} ({ROLES.get(ev.rol, ev.rol).lower()}, matrícula profesional "
            f"{ev.matricula or 'no registrada'}), que no puede firmar la ficha técnica: la firma el (la) revisor(a) de "
            "segundo nivel, ingeniero(a) con matrícula profesional, con su concepto escrito adjunto (sección 8)."
        )
    elif revision:
        texto = (
            "Firma el (la) ingeniero(a) de campo, con el concepto escrito del (de la) revisor(a) de segundo nivel "
            f"adjunto (sección 8): {_campo(revision, 'revisor_nombre', '') or _campo(revision, 'revisor_id', '')}, "
            f"matrícula profesional {_campo(revision, 'revisor_matricula', '') or 'no registrada'}."
        )
    elif sin_matricula:
        texto = (
            "Quien hizo la inspección no es ingeniero(a) con matrícula profesional: la ficha no puede firmarse hasta la "
            "revisión de segundo nivel, y la firma el (la) revisor(a)."
        )
    else:
        return ""
    return escapar_latex(texto) + "\\par\n"


def valores_ficha(
    inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion, revision: Any = None
) -> dict[str, str]:
    """Valores (ya escapados) de los marcadores de ``ficha.tex``.

    ``revision`` es el registro de ``revision.aplicar_concepto`` cuando la ficha
    se emite tras la revisión de segundo nivel: agrega el bloque del revisor, la
    resolución de cada alerta y, si corresponde, su firma.
    """
    v = _valores_comunes(inspeccion, resultado, tablas, revision)
    e = inspeccion.edificacion
    v.update(
        {
            "DIVIPOLA": escapar_latex(e.municipio_divipola),
            "COORDENADAS": escapar_latex(formato_coordenadas(e.lat, e.lon)),
            "USO": escapar_latex(USOS.get(e.uso, e.uso)),
            "ESENCIAL": _si_no(e.esencial),
            "SISTEMA": escapar_latex(SISTEMAS.get(e.sistema, e.sistema)),
            "TAXONOMIA_GEM": escapar_latex(e.taxonomia_gem),
            "PISOS": escapar_latex(e.pisos),
            "EPOCA": escapar_latex(EPOCAS.get(e.epoca, e.epoca)),
            "EVENTO_ID": escapar_latex(inspeccion.evento_id),
            "ZONA_REPLICAS": escapar_latex(inspeccion.zona_replicas or "sin asignar"),
            "NIVEL_REPLICAS": escapar_latex(resultado.nivel_replicas),
            "ORIGEN": escapar_latex(inspeccion.origen),
            "VERSION_FORMULARIO": escapar_latex(inspeccion.version_formulario or "—"),
            "TABLA_R": _tabla_r(resultado, tablas),
            "R_MIN": escapar_latex(formato_decimal(resultado.r_min)),
            "PISO_CRITICO": escapar_latex(resultado.piso_critico if resultado.piso_critico is not None else "—"),
            "DIRECCION_CRITICA": escapar_latex(resultado.direccion_critica or "—"),
            "BANDA": escapar_latex(_texto_banda_jbdpa(resultado.banda, tablas)),
            "CATEGORIA_R": escapar_latex(resultado.categoria_r or "—"),
            "RESUMEN_ELEMENTOS": _tabla_resumen_elementos(inspeccion),
            "ELEMENTOS_DANADOS": _tabla_elementos_danados(inspeccion),
            "PREVALENTES": _tabla_prevalentes(inspeccion),
            "CATEGORIA_PREVALENTES": escapar_latex(resultado.categoria_prevalentes or "ninguna"),
            "NO_ESTRUCTURAL": _bloque_no_estructural(inspeccion),
            "CATEGORIA_NO_ESTRUCTURAL": escapar_latex(resultado.categoria_no_estructural or "ninguna"),
            "DESCRIPCION_CATEGORIA": escapar_latex(DESCRIPCION_CATEGORIA[resultado.categoria]),
            "PRIORIDAD": escapar_latex(resultado.prioridad),
            "CAUSA": escapar_latex(CAUSAS.get(resultado.causa, resultado.causa)),
            "MEDIDA_INMEDIATA": _texto_medida_ficha(inspeccion, resultado, tablas),
            "EXPLICACION": _explicacion(resultado, revision),
            "ALERTAS": _tabla_alertas(resultado, revision),
            "ESTADO": escapar_latex(ESTADOS.get(resultado.estado, resultado.estado)),
            "REVISION": _texto_revision(resultado, tablas, revision),
            "OBSERVACIONES": _libre(inspeccion.observaciones, saltos=True) or "—",
            "CALCULADO_EN": escapar_latex(resultado.calculado_en),
            "HUELLA": escapar_latex(resultado.huella_entrada),
            "ESTADO_TABLAS": escapar_latex(tablas.estado),
            "APROBACION_TABLAS": escapar_latex(tablas.aprobacion),
            "VERSION_SOFTWARE": escapar_latex(__version__),
            "FIRMA_NOTA": _nota_firma(inspeccion, resultado, revision),
        }
    )
    return v


def _que_se_inspecciono(inspeccion: Inspeccion) -> str:
    e = inspeccion.edificacion
    pisos_con_elementos = len({el.piso for el in inspeccion.elementos})
    n = len(inspeccion.elementos)
    generales = (
        "las condiciones generales (inclinación, cimentación y terreno, escaleras y salidas, edificaciones vecinas) y "
        "los elementos que no sostienen la edificación (fachadas, muros divisorios, cielos rasos e instalaciones)."
    )
    if n:
        estructura = (
            f"Se revisaron uno a uno {_plural(n, 'elemento que sostiene', 'elementos que sostienen')} la edificación "
            f"({tipos_en_lenguaje_claro(inspeccion)}) en {_plural(pisos_con_elementos, 'piso', 'pisos')}; "
        )
    else:
        estructura = "No se registraron elementos que sostienen la edificación; se revisaron "
    items = [
        f"Edificación: «{depurar_texto(e.nombre)}» (código {e.id}), en {e.municipio} ({e.departamento}).",
        f"Uso: {USO_LLANO.get(e.uso, e.uso)}. Pisos: {e.pisos}. Sistema estructural: "
        f"{SISTEMAS.get(e.sistema, e.sistema).lower()}.",
        f"Fecha de la inspección: {fecha_larga(inspeccion.fecha)} (inspección {inspeccion.id}).",
        estructura + generales,
    ]
    return _lista(escapar_latex(i) for i in items)


def _que_dano(inspeccion: Inspeccion) -> str:
    conteo = Counter(el.clase for el in inspeccion.elementos)
    n = len(inspeccion.elementos)
    items: list[str] = []
    if n == 0:
        items.append("No se registraron elementos de la estructura.")
    else:
        partes = [f"{conteo[c]} con {DANO_CLASE_LLANO[c]} (clase {c})" for c in reversed(CLASES) if c != "0" and conteo[c]]
        if conteo["0"]:
            partes.append(f"{conteo['0']} {DANO_CLASE_LLANO['0']}")
        items.append(f"En los {n} elementos que sostienen la edificación: " + "; ".join(partes) + ".")
    if inspeccion.prevalentes:
        condiciones = [CONDICION_LLANA.get(c.codigo, "condición grave registrada por el evaluador") for c in inspeccion.prevalentes]
        items.append("Condiciones graves: " + "; ".join(condiciones) + ".")
    else:
        items.append("No se encontraron condiciones graves (inclinación, cimentación o terreno, escaleras o salidas, edificaciones vecinas, muros que puedan volcarse).")
    ne = inspeccion.no_estructural
    no_estr: list[str] = []
    if ne.nivel in ("leve", "moderado", "severo"):
        no_estr.append(f"daño {ne.nivel} en elementos que no sostienen la edificación")
    if ne.riesgo_caida:
        no_estr.append(
            "hay elementos que pueden caer"
            + (" en un área que puede aislarse dejando libres las salidas" if ne.area_aislable else "")
        )
    if ne.gas_o_electrico:
        no_estr.append("hay fuga de gas o riesgo eléctrico")
    if ne.perdida_servicios:
        no_estr.append("se perdieron servicios básicos")
    if no_estr:
        items.append("Elementos no estructurales: " + "; ".join(no_estr) + ".")
    else:
        items.append("No se encontró daño importante en los elementos no estructurales.")
    return _lista(escapar_latex(i) for i in items)


def _por_que(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion, revision: Any = None) -> str:
    e = inspeccion.edificacion
    nivel = resultado.nivel_replicas
    causa = resultado.causa
    if causa == "revision_segundo_nivel":
        nombre = (_campo(revision, "revisor_nombre", "") or "") if revision else ""
        cat_ev = (_campo(revision, "categoria_evaluador", "") or "") if revision else ""
        texto = (
            "La categoría la fijó la revisión de segundo nivel: el (la) revisor(a)"
            + (f" {nombre}" if nombre else "")
            + ", ingeniero(a) con matrícula, revisó la inspección y propuso una categoría más restrictiva que la del "
            "cálculo" + (f" ({cat_ev})" if cat_ev else "") + "; prevalece la más restrictiva."
        )
        concepto = depurar_texto(_campo(revision, "concepto", "") or "").strip() if revision else ""
        if concepto:
            texto += f" Concepto del revisor: «{concepto.rstrip('.')}»."
    elif causa == "prevalente":
        condiciones = [CONDICION_LLANA.get(c.codigo, "condición grave registrada por el evaluador") for c in inspeccion.prevalentes]
        texto = "Se encontró una condición grave que por sí sola fija la categoría, sin importar el resto del daño"
        texto += (": " + "; ".join(condiciones) + ".") if condiciones else "."
    elif causa == "no_estructural":
        texto = (
            "La categoría la fija el daño en elementos que no sostienen la edificación (por ejemplo, "
            "fachadas, muros divisorios, cielos rasos o instalaciones)."
        )
        vuelta = categoria_de_vuelta(resultado)
        if vuelta == "A":
            texto += " El daño en la estructura, por sí solo, no lleva a una categoría más restrictiva."
        else:
            texto += (
                f" Además, el daño en la estructura da por sí solo la categoría {vuelta} "
                f"({NOMBRE_CATEGORIA[vuelta].lower()})."
            )
    elif causa == "margen_tipologia":
        r_casi = float(tablas.parametros.get("margen_tipologias", {}).get("r_casi_uno", 0.98))
        sistema = SISTEMA_LLANO.get(e.sistema, SISTEMAS.get(e.sistema, e.sistema).lower())
        texto = (
            f"Para construcciones de {sistema} las tablas de laboratorio aún no tienen datos propios de daño. "
            f"Con un nivel de réplicas {nivel}, la ocupación normal solo se recomienda cuando la pérdida de "
            f"capacidad es casi nula (menos de un {formato_porcentaje(1.0 - r_casi)})."
        )
    elif resultado.r_min is None:
        texto = (
            "Con los elementos registrados no se pudo estimar cuánta capacidad perdió la estructura: por precaución, "
            "la categoría es como mínimo C hasta que se registren los elementos que la sostienen."
        )
    else:
        tipos = tipos_en_lenguaje_claro(inspeccion, solo_en_r=True) or "columnas y muros"
        texto = (
            f"La categoría resulta del daño encontrado en los elementos que sostienen la edificación "
            f"({tipos}), combinado con la actividad de réplicas de la zona."
        )
        escalan = tablas.parametros.get("uso_esencial", {}).get("niveles_que_escalan", [])
        if e.esencial and nivel in escalan:
            articulo = "un" if e.uso == "salud" else "una"
            texto += (
                f" Por tratarse de {articulo} {USO_LLANO.get(e.uso, e.uso)} y con un nivel de réplicas "
                f"{nivel}, la categoría sube un nivel."
            )
    if any(_campo(a, "codigo") == "zona_sin_nivel" for a in resultado.alertas):
        if inspeccion.zona_replicas:
            texto += (
                f" La zona de réplicas de la edificación aún no tiene nivel asignado: por precaución se usó el nivel "
                f"{nivel} hasta que el equipo técnico lo fije."
            )
        else:
            texto += (
                f" La edificación no tiene una zona de réplicas asignada: por precaución se usó el nivel {nivel} "
                "hasta que el equipo técnico lo fije."
            )
    else:
        texto += f" El nivel de réplicas que el equipo técnico fijó para la zona es {nivel}."
    return escapar_latex(texto)


def _antes_de_volver(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> str:
    cat = resultado.categoria
    vuelta = categoria_de_vuelta(resultado)
    medida = depurar_texto(resultado.medida_inmediata.strip()) if resultado.causa == "no_estructural" else ""
    medidas_ne = ""
    if not medida and resultado.categoria_no_estructural:
        medidas_ne = depurar_texto(medidas_no_estructurales(inspeccion, tablas))
    if vuelta == "A":
        verificacion = (
            "Cuando la medida esté hecha, un profesional la verifica y la registra; solo entonces puede "
            "volver a la ocupación normal (no es automático)."
        )
    else:
        verificacion = (
            "Cuando la medida esté hecha, un profesional la verifica y la registra (no es automático); aun así, la "
            f"edificación sigue en la categoría {vuelta} ({NOMBRE_CATEGORIA[vuelta].lower()}) por el daño en la "
            "estructura, que debe repararse con seguimiento técnico."
        )
    items: list[str] = []
    if cat == "A":
        items.append("Puede seguir ocupando la edificación. Haga las reparaciones menores (fisuras y acabados) con asesoría técnica.")
    elif cat == "B":
        items.append(
            "Puede ocuparse solo con restricciones: no use las partes con daño visible ni se acerque a los elementos "
            "que puedan caer, y siga las indicaciones de la autoridad competente y del profesional que haga el seguimiento."
        )
        if resultado.causa == "no_estructural":
            items.append("Hay que hacer la medida inmediata indicada y un seguimiento técnico.")
        else:
            items.append("Hay que reparar el daño con asesoría técnica y hacer un seguimiento técnico.")
        if medida:
            items.append(f"Medida inmediata indicada: {medida}")
            items.append(verificacion)
    elif cat == "C":
        if resultado.causa == "no_estructural":
            if vuelta == "A":
                items.append("Hay que desocuparla temporalmente. Como la causa es solo no estructural, basta con la medida inmediata indicada.")
            else:
                items.append(
                    "Hay que desocuparla temporalmente. La medida inmediata indicada no basta para volver a la ocupación "
                    "normal: la estructura también tiene daño que debe repararse."
                )
            if medida:
                items.append(f"Medida inmediata indicada: {medida}")
            items.append(verificacion)
        else:
            items.append("Hay que desocuparla temporalmente y apuntalarla.")
            items.append("Antes de volver a ocuparla, un ingeniero debe hacer un estudio detallado y definir la reparación.")
    else:
        items.append("No ocupe la edificación. La edificación y su entorno deben aislarse.")
        items.append("Un estudio técnico detallado definirá la intervención que necesita; mientras tanto, nadie debe permanecer en ella ni a su alrededor.")
    if medidas_ne:
        items.append(f"Además, por los elementos que no sostienen la edificación: {medidas_ne}")
    if inspeccion.no_estructural.gas_o_electrico:
        items.append("Hay fuga de gas o riesgo eléctrico: el servicio debe cortarse antes de volver a ocuparla.")
    return _lista(escapar_latex(i, saltos=False) for i in items)


def _que_hacer(inspeccion: Inspeccion, resultado: Resultado) -> str:
    cat = resultado.categoria
    municipio = inspeccion.edificacion.municipio
    items: list[str] = []
    if cat in ("C", "D"):
        items.append("Salga con calma y no vuelva a entrar mientras la autoridad no lo autorice.")
    elif cat == "B":
        items.append("Respete las señales y el aislamiento que se instalen, y no use las partes con daño visible.")
    items.append(
        "Si ocurre un sismo fuerte o nota grietas nuevas, inclinaciones, crujidos o desprendimientos, "
        "salga y pida una nueva inspección."
    )
    items.append(
        f"Para dudas, para pedir una nueva inspección o para conocer la decisión de la autoridad, acuda a la "
        f"oficina de gestión del riesgo de desastres de {municipio}. En una emergencia, llame a la línea 123."
    )
    return _lista(escapar_latex(i) for i in items)


def _validez(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> str:
    texto = (
        f"Este informe describe el estado observado el {fecha_larga(inspeccion.fecha)}. Pierde vigencia si "
        "ocurre un sismo fuerte o si aparecen grietas nuevas; en ese caso hace falta una nueva inspección."
    )
    if resultado.estado == "en_revision":
        horas = formato_numero(plazo_revision_horas(tablas))
        vence = vencimiento_revision(resultado, tablas)
        texto += (
            f" Falta la revisión de segundo nivel, que debe hacerse en un plazo "
            f"máximo de {horas} horas"
        )
        texto += f" (hasta el {formato_fecha_hora(vence)})." if vence else "."
        if aviso_corresponde(resultado, tablas):
            tipo = "uso restringido" if resultado.categoria == "B" else "no ocupación"
            texto += f" Mientras tanto rige el aviso provisional de {tipo}."
        texto += " Si la revisión cambia la categoría, prevalece la más restrictiva."
    return escapar_latex(texto)


def _revision_llana(resultado: Resultado, tablas: TablasCalibracion, revision: Any) -> str:
    """Estado de la revisión de segundo nivel para el informe (sin escapar)."""
    if resultado.estado == "en_revision":
        horas = formato_numero(plazo_revision_horas(tablas))
        vence = vencimiento_revision(resultado, tablas)
        return f"pendiente (plazo máximo de {horas} horas" + (f", hasta el {formato_fecha_hora(vence)})" if vence else ")")
    if revision:
        nombre = _campo(revision, "revisor_nombre", "") or _campo(revision, "revisor_id", "")
        matricula = _campo(revision, "revisor_matricula", "") or "no registrada"
        return f"hecha el {fecha_larga(str(_campo(revision, 'fecha', '')))} por {nombre}, matrícula profesional {matricula}"
    if resultado.requiere_segundo_nivel:
        return "hecha (registrada en la plataforma)"
    return "no requerida"


def valores_informe(
    inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion, revision: Any = None
) -> dict[str, str]:
    """Valores (ya escapados) de los marcadores de ``informe.tex``."""
    v = _valores_comunes(inspeccion, resultado, tablas, revision)
    banda = banda_perdida(resultado.r_min)
    ev = inspeccion.evaluador
    nota_revisor = ""
    if revision and _campo(revision, "firma_revisor", False):
        nota_revisor = escapar_latex(
            f"La inspección la hizo {ev.nombre}, que no es ingeniero(a) con matrícula profesional; por eso firma el (la) "
            "revisor(a) de segundo nivel."
        ) + "\\par\n"
    provisional = (
        f"sí, porque el protocolo {resultado.version_protocolo} todavía no está validado"
        if resultado_provisional(resultado)
        else "no: protocolo validado"
    )
    v.update(
        {
            "QUE_SE_INSPECCIONO": _que_se_inspecciono(inspeccion),
            "QUE_DANO": _que_dano(inspeccion),
            "POR_QUE": _por_que(inspeccion, resultado, tablas, revision),
            "BANDA_PERDIDA": escapar_latex(banda or "no estimada"),
            "RANGO_PERDIDA": escapar_latex(f" ({rango_perdida(banda)})" if banda else ""),
            "INCERTIDUMBRE": escapar_latex(texto_incertidumbre(resultado.r_min)),
            "ANTES_DE_VOLVER": _antes_de_volver(inspeccion, resultado, tablas),
            "QUE_HACER": _que_hacer(inspeccion, resultado),
            "VALIDEZ": _validez(inspeccion, resultado, tablas),
            "PROVISIONAL": escapar_latex(provisional),
            "REVISION_INFORME": escapar_latex(_revision_llana(resultado, tablas, revision)),
            "REVISOR_INFORME": nota_revisor,
        }
    )
    return v


def valores_aviso(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> dict[str, str]:
    """Valores (ya escapados) de los marcadores de ``aviso.tex``."""
    v = _valores_comunes(inspeccion, resultado, tablas)
    cat = resultado.categoria
    if cat == "B":
        titular = "USO RESTRINGIDO"
        instruccion = (
            "Uso restringido mientras se completa la revisión de segundo nivel: no use las partes con daño visible ni "
            "se acerque a los elementos que puedan caer."
        )
    else:
        titular = "NO OCUPAR"
        instruccion = "Nadie debe permanecer en esta edificación mientras se completa la revisión de segundo nivel."
    medida = resultado.medida_inmediata.strip() if resultado.causa == "no_estructural" else ""
    if medida:
        bloque = "\\textbf{Medida inmediata:} " + _libre(medida, saltos=True) + "\\par\n"
    else:
        medidas_ne = medidas_no_estructurales(inspeccion, tablas) if resultado.categoria_no_estructural else ""
        bloque = (
            "\\textbf{Medidas por los elementos que no sostienen la edificación:} " + _libre(medidas_ne, saltos=True) + "\\par\n"
            if medidas_ne
            else ""
        )
    v.update(
        {
            "TITULAR": escapar_latex(titular),
            "INSTRUCCION": escapar_latex(instruccion),
            "MEDIDA": bloque,
        }
    )
    return v


# ---------------------------------------------------------------------------
# Generación y compilación
# ---------------------------------------------------------------------------


def _buscar_ejecutable(nombre: str, variable: str) -> str | None:
    """Busca un ejecutable: variable de entorno, PATH y ubicaciones usuales de TeX Live."""
    explicito = os.environ.get(variable)
    if explicito:
        return explicito if Path(explicito).is_file() else None
    encontrado = shutil.which(nombre)
    if encontrado:
        return encontrado
    patrones = [
        f"C:/texlive/*/bin/windows/{nombre}.exe",
        f"C:/texlive/*/bin/win32/{nombre}.exe",
        f"/usr/local/texlive/*/bin/*/{nombre}",
        f"/opt/texlive/*/bin/*/{nombre}",
    ]
    for patron in patrones:
        candidatos = sorted(glob.glob(patron), reverse=True)
        if candidatos:
            return candidatos[0]
    return None


def encontrar_xelatex() -> str | None:
    """Ruta de ``xelatex`` (variable ``PRECARE_XELATEX``, PATH o TeX Live) o ``None``."""
    return _buscar_ejecutable("xelatex", "PRECARE_XELATEX")


def encontrar_pdftotext() -> str | None:
    """Ruta de ``pdftotext`` (variable ``PRECARE_PDFTOTEXT``, PATH, junto a xelatex) o ``None``."""
    ruta = _buscar_ejecutable("pdftotext", "PRECARE_PDFTOTEXT")
    if ruta:
        return ruta
    xelatex = encontrar_xelatex()
    if xelatex:
        for nombre in ("pdftotext.exe", "pdftotext"):
            vecino = Path(xelatex).with_name(nombre)
            if vecino.is_file():
                return str(vecino)
    return None


LIMITE_RUTA_COMPILACION: int = 200
"""Longitud de ruta desde la que se compila (o se lee) una copia en un directorio temporal corto.

XeLaTeX y pdftotext de TeX Live en Windows no abren ni escriben archivos cuya
ruta completa pasa de unos 257 caracteres (límite MAX_PATH del sistema), aunque
Python sí pueda crearlos: en la campaña de laboratorio fallaban así los
documentos de los casos con nombres de directorio largos.
"""
MARGEN_DIRECTORIO_TEMPORAL: int = 60
"""Caracteres que se reservan al directorio temporal y al nombre del archivo dentro de la base corta."""


def _ruta_corta_windows(ruta: str) -> str:
    """Forma 8.3 de una ruta en Windows (``C:\\Users\\SEBAST~1\\...``), o la misma ruta si no hay."""
    if os.name != "nt":
        return ruta
    try:
        import ctypes

        bufer = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(ruta), bufer, 1024)  # type: ignore[attr-defined]
        if 0 < n < 1024:
            return bufer.value
    except (AttributeError, OSError, ValueError):
        pass
    return ruta


def base_temporal_corta() -> Path | None:
    """Directorio base para las copias temporales, con ruta lo bastante corta para XeLaTeX y pdftotext.

    Prueba el directorio temporal del sistema, ``%LOCALAPPDATA%\\Temp`` y la forma
    8.3 de cada uno; devuelve el primero que existe y deja al menos
    ``MARGEN_DIRECTORIO_TEMPORAL`` caracteres bajo ``LIMITE_RUTA_COMPILACION``, o
    ``None`` si ninguno (por ejemplo, con TEMP apuntando a una ruta muy larga y
    sin nombres 8.3).
    """
    bases = [tempfile.gettempdir()]
    if os.environ.get("LOCALAPPDATA"):
        bases.append(os.path.join(os.environ["LOCALAPPDATA"], "Temp"))
    candidatos: list[str] = []
    for base in bases:
        candidatos += [base, _ruta_corta_windows(base)]
    for c in candidatos:
        if c and os.path.isdir(c) and len(c) + MARGEN_DIRECTORIO_TEMPORAL <= LIMITE_RUTA_COMPILACION:
            return Path(c)
    return None


@contextlib.contextmanager
def directorio_temporal_corto(prefijo: str = "precare_tex_") -> Iterator[Path | None]:
    """Directorio temporal con ruta corta (se borra al salir); ``None`` si el entorno no ofrece uno."""
    base = base_temporal_corta()
    if base is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix=prefijo, dir=base, ignore_cleanup_errors=True) as tmp:
        yield Path(tmp)


def entorno_reproducible(instante: str | None) -> dict[str, str] | None:
    """Entorno de XeLaTeX con ``SOURCE_DATE_EPOCH`` en ``instante`` (ISO 8601) y ``FORCE_SOURCE_DATE=1``.

    Así la fecha de creación y el identificador del PDF salen del instante del
    documento y no del reloj de la compilación: el mismo .tex da el mismo PDF
    byte a byte. Sin zona horaria, el instante se toma en hora de Colombia.
    ``None`` (entorno sin cambios) si ``instante`` falta o no es una fecha.
    """
    dt = leer_fecha_hora(instante)
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=-5)))
    entorno = dict(os.environ)
    entorno["SOURCE_DATE_EPOCH"] = str(int(dt.timestamp()))
    entorno["FORCE_SOURCE_DATE"] = "1"
    return entorno


def _correr_xelatex(xelatex: str, ruta_tex: Path, entorno: dict[str, str] | None = None) -> bool:
    """Una pasada de XeLaTeX en el directorio del archivo; True si dejó el PDF."""
    orden = [xelatex, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "-file-line-error", ruta_tex.name]
    try:
        proceso = subprocess.run(
            orden,
            cwd=ruta_tex.parent,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=TIEMPO_MAXIMO_COMPILACION_S,
            check=False,
            env=entorno,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proceso.returncode == 0 and ruta_tex.with_suffix(".pdf").is_file()


def compilar_pdf(ruta_tex: Path | str, conservar_log: bool = False, *, instante: str | None = None) -> Path | None:
    """Compila ``ruta_tex`` con XeLaTeX en su propio directorio (una pasada).

    Devuelve la ruta del PDF, o ``None`` si no hay XeLaTeX o la compilación
    falla (en ese caso se conserva el ``.log``). Borra antes el PDF anterior
    para no devolver uno viejo y quita los auxiliares al terminar. Si la ruta
    pasa de ``LIMITE_RUTA_COMPILACION`` caracteres, compila una copia en un
    directorio temporal corto (:func:`directorio_temporal_corto`) y trae de vuelta
    el PDF (y el ``.log`` cuando se conserva), porque XeLaTeX no maneja rutas
    largas en Windows; si el entorno no ofrece un directorio corto, devuelve
    ``None``. Con ``instante`` (ISO 8601) la compilación es reproducible
    (:func:`entorno_reproducible`).
    """
    ruta_tex = Path(ruta_tex).resolve()
    xelatex = encontrar_xelatex()
    if xelatex is None or not ruta_tex.is_file():
        return None
    entorno = entorno_reproducible(instante)
    pdf = ruta_tex.with_suffix(".pdf")
    try:
        pdf.unlink(missing_ok=True)
    except OSError:
        pass
    if len(str(ruta_tex)) > LIMITE_RUTA_COMPILACION:
        with directorio_temporal_corto() as tmp:
            if tmp is None:
                return None
            copia = tmp / "documento.tex"
            shutil.copyfile(ruta_tex, copia)
            correcto = _correr_xelatex(xelatex, copia, entorno)
            try:
                if correcto:
                    shutil.copyfile(copia.with_suffix(".pdf"), pdf)
                if (conservar_log or not correcto) and copia.with_suffix(".log").is_file():
                    shutil.copyfile(copia.with_suffix(".log"), ruta_tex.with_suffix(".log"))
            except OSError:
                correcto = False
        return pdf if correcto else None
    correcto = _correr_xelatex(xelatex, ruta_tex, entorno)
    for extension in (".aux", ".out"):
        try:
            ruta_tex.with_suffix(extension).unlink(missing_ok=True)
        except OSError:
            pass
    if correcto and not conservar_log:
        try:
            ruta_tex.with_suffix(".log").unlink(missing_ok=True)
        except OSError:
            pass
    return pdf if correcto else None


def extraer_texto_pdf(ruta_pdf: Path | str) -> str | None:
    """Texto de un PDF con ``pdftotext`` (páginas separadas por ``\\f``) o ``None``.

    Si la ruta pasa de ``LIMITE_RUTA_COMPILACION`` caracteres, lee una copia en un
    directorio temporal corto (pdftotext no abre rutas largas en Windows).
    """
    exe = encontrar_pdftotext()
    if exe is None:
        return None
    ruta = Path(ruta_pdf)
    if len(str(ruta.resolve())) > LIMITE_RUTA_COMPILACION:
        with directorio_temporal_corto("precare_pdf_") as tmp:
            if tmp is None:
                return None
            copia = tmp / "documento.pdf"
            try:
                shutil.copyfile(ruta, copia)
            except OSError:
                return None
            return _pdftotext(exe, copia)
    return _pdftotext(exe, ruta)


def _pdftotext(exe: str, ruta_pdf: Path) -> str | None:
    try:
        proceso = subprocess.run(
            [exe, "-enc", "UTF-8", str(ruta_pdf), "-"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proceso.returncode != 0:
        return None
    return proceso.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _documento(
    tipo: str,
    valores: dict[str, str],
    inspeccion: Inspeccion,
    directorio: Path | str,
    compilar: bool,
    instante: str | None = None,
) -> dict[str, Any]:
    texto = rellenar_plantilla(cargar_plantilla(tipo), valores)
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta_tex = directorio / f"{tipo}_{nombre_archivo_seguro(inspeccion.id)}.tex"
    ruta_tex.write_text(texto, encoding="utf-8", newline="\n")
    ruta_pdf = compilar_pdf(ruta_tex, instante=instante) if compilar else None
    return {
        "tipo": tipo,
        "tex": ruta_tex,
        "pdf": ruta_pdf,
        "sha256_tex": sha256_archivo(ruta_tex),
        "sha256_pdf": sha256_archivo(ruta_pdf) if ruta_pdf else None,
    }


def generar_ficha(
    inspeccion: Inspeccion,
    resultado: Resultado,
    tablas: TablasCalibracion,
    directorio: Path | str,
    compilar: bool = True,
    *,
    revision: Any = None,
    instante: str | None = None,
) -> dict[str, Any]:
    """Escribe ``ficha_<inspección>.tex`` y, si se pide y se puede, su PDF.

    ``revision`` es el registro de la revisión de segundo nivel cuando la ficha
    se emite tras ella. ``instante`` (por defecto ``calculado_en``) fija la fecha
    del PDF para que la compilación sea reproducible. Devuelve ``{"tipo", "tex",
    "pdf", "sha256_tex", "sha256_pdf"}`` con ``pdf`` en ``None`` si no se compiló.
    """
    return _documento(
        "ficha", valores_ficha(inspeccion, resultado, tablas, revision), inspeccion, directorio, compilar,
        instante or resultado.calculado_en,
    )


def generar_informe(
    inspeccion: Inspeccion,
    resultado: Resultado,
    tablas: TablasCalibracion,
    directorio: Path | str,
    compilar: bool = True,
    *,
    revision: Any = None,
    instante: str | None = None,
) -> dict[str, Any]:
    """Escribe el informe para los ocupantes (``informe_<inspección>.tex``) y su PDF."""
    return _documento(
        "informe", valores_informe(inspeccion, resultado, tablas, revision), inspeccion, directorio, compilar,
        instante or resultado.calculado_en,
    )


def generar_aviso(
    inspeccion: Inspeccion,
    resultado: Resultado,
    tablas: TablasCalibracion,
    directorio: Path | str,
    compilar: bool = True,
    *,
    revision: Any = None,
    instante: str | None = None,
) -> dict[str, Any]:
    """Escribe el aviso provisional (``aviso_<inspección>.tex``) y su PDF cuando corresponde.

    Si no corresponde (ver :func:`aviso_corresponde`) no escribe nada y devuelve
    ``tex`` y ``pdf`` en ``None`` con el motivo. No borra avisos anteriores: el
    aviso que estuvo vigente es parte del registro. ``revision`` se acepta por
    simetría con los otros documentos: con la revisión hecha no hay aviso.
    """
    if not aviso_corresponde(resultado, tablas):
        _verificar(inspeccion, resultado)
        return {
            "tipo": "aviso",
            "tex": None,
            "pdf": None,
            "sha256_tex": None,
            "sha256_pdf": None,
            "motivo": "No corresponde aviso provisional: solo se emite para B, C o D con la revisión de segundo nivel pendiente.",
        }
    return _documento(
        "aviso", valores_aviso(inspeccion, resultado, tablas), inspeccion, directorio, compilar,
        instante or resultado.calculado_en,
    )


def generar_documentos(
    inspeccion: Inspeccion,
    resultado: Resultado,
    tablas: TablasCalibracion,
    directorio: Path | str,
    compilar: bool = True,
    *,
    revision: Any = None,
    instante: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Ficha, informe y (si corresponde) aviso provisional de una inspección."""
    opciones = {"revision": revision, "instante": instante}
    return {
        "ficha": generar_ficha(inspeccion, resultado, tablas, directorio, compilar, **opciones),
        "informe": generar_informe(inspeccion, resultado, tablas, directorio, compilar, **opciones),
        "aviso": generar_aviso(inspeccion, resultado, tablas, directorio, compilar, **opciones),
    }


__all__ = [
    "AVISO_LABORATORIO",
    "COLOR_CATEGORIA",
    "DIRECTORIO_PLANTILLAS",
    "MARGEN_INCERTIDUMBRE_R",
    "UMBRAL_PERDIDA_LEVE",
    "UMBRAL_PERDIDA_MODERADA",
    "aviso_corresponde",
    "banda_perdida",
    "banda_perdida_vecina",
    "base_temporal_corta",
    "categoria_de_vuelta",
    "directorio_temporal_corto",
    "entorno_reproducible",
    "medidas_no_estructurales",
    "resultado_provisional",
    "cargar_plantilla",
    "color_texto_sobre",
    "compilar_pdf",
    "contraste",
    "encontrar_pdftotext",
    "encontrar_xelatex",
    "escapar_latex",
    "extraer_texto_pdf",
    "fecha_larga",
    "formato_decimal",
    "formato_numero",
    "generar_aviso",
    "generar_documentos",
    "generar_ficha",
    "generar_informe",
    "marcadores",
    "rango_perdida",
    "rellenar_plantilla",
    "texto_incertidumbre",
    "valores_aviso",
    "valores_ficha",
    "valores_informe",
    "vencimiento_revision",
]
