# SPDX-License-Identifier: GPL-3.0-or-later
"""Formulario de captura de pre-CaRe v0-lab (XLSForm para ODK Collect o KoboCollect).

Este módulo es la especificación única del formulario. De las filas de
``SURVEY``, ``CHOICES`` y ``SETTINGS`` salen:

- el XLSForm (``construir_xlsform``, con openpyxl), con las hojas ``survey``,
  ``choices`` y ``settings``;
- el XForm que cargan ODK Collect y ODK Central (``convertir_xform``, con
  pyxform);
- la lista de campos con su tipo, su grupo o repetición y su lista de opciones
  (``campos``), contra la que ``captura`` lee los envíos.

Las listas de opciones salen de los vocabularios de ``modelo`` (usos, sistemas,
épocas, tipos de elemento, condiciones que prevalecen, clases de daño, niveles
no estructurales), de modo que el formulario y el motor de cálculo usan los
mismos códigos. Los municipios se identifican con el código DIVIPOLA del DANE y
cada uno lleva la zona de réplicas que le asignan las tablas v0-lab; al elegir
el municipio, el formulario llena la zona (el evaluador no calcula
probabilidades: el nivel de réplicas lo fija el equipo y lo aplica la
plataforma).

Es un formulario de laboratorio: no se ha probado en campo.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import AVISO_LABORATORIO
from .modelo import (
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

FORM_ID = "care_v0lab"
VERSION_FORMULARIO = "2026102101"
TITULO_FORMULARIO = "pre-CaRe v0-lab: inspección por elemento (prototipo de laboratorio)"
DIRECTORIO_FORMULARIO = Path(__file__).resolve().parents[1] / "formulario"

MAX_PIXELES = 1024
PARAMETROS_FOTO = f"max-pixels={MAX_PIXELES}"
CLASE_MIN_FOTO = "II"
"""Clase de daño desde la que la fotografía del elemento es obligatoria."""
CLASES_CON_FOTO: tuple[str, ...] = CLASES[CLASES.index(CLASE_MIN_FOTO):]
PISOS_MAX = 60
EVENTO_POR_DEFECTO = "SGC-20260810"
SISTEMAS_CON_RELACION_MURO_COLUMNA: tuple[str, ...] = ("portico_cr_relleno", "mamposteria_confinada")
"""Sistemas en los que se pide la fotografía de la relación muro-columna."""

# ---------------------------------------------------------------------------
# Vocabularios propios del formulario
# ---------------------------------------------------------------------------

ROLES: dict[str, str] = {
    "evaluador": "Evaluador (sin matrícula profesional)",
    "ingeniero": "Ingeniero con matrícula profesional (firma la ficha)",
}

SI_NO: dict[str, str] = {"si": "Sí", "no": "No"}

DEPARTAMENTOS: dict[str, str] = {"05": "Antioquia", "27": "Chocó", "52": "Nariño"}
"""Departamentos por código DIVIPOLA (dos dígitos)."""


@dataclass(frozen=True)
class Municipio:
    """Municipio del formulario, con su código DIVIPOLA y su zona de réplicas."""

    divipola: str
    nombre: str
    departamento: str
    """Código DIVIPOLA del departamento (los dos primeros dígitos)."""
    zona: str
    """Zona de réplicas de las tablas v0-lab ("" si no tiene)."""
    lat: float
    lon: float
    """Coordenadas de la cabecera municipal (DANE), en grados decimales."""


MUNICIPIOS: dict[str, Municipio] = {
    m.divipola: m
    for m in (
        Municipio("05001", "Medellín", "05", "", 6.246631, -75.581775),
        Municipio("27001", "Quibdó", "27", "pacifico_centro", 5.682166, -76.638144),
        Municipio("27250", "El Litoral del San Juan", "27", "pacifico_centro", 4.259564, -77.363702),
        Municipio("27361", "Istmina", "27", "pacifico_centro", 5.153946, -76.68518),
        Municipio("27660", "San José del Palmar", "27", "pacifico_centro", 4.896954, -76.234227),
        Municipio("52079", "Barbacoas", "52", "narino_costa", 1.671733, -78.13765),
        Municipio("52250", "El Charco", "52", "narino_costa", 2.479688, -78.110217),
        Municipio("52835", "San Andrés de Tumaco", "52", "narino_costa", 1.807399, -78.764073),
    )
}

ZONAS: dict[str, str] = {
    "pacifico_centro": "Zona cercana al epicentro (Chocó)",
    "narino_costa": "Costa de Nariño",
    "enjambre_choco": "Enjambre sísmico del Chocó (se modela aparte)",
}
"""Zonas de réplicas de ``tablas/v0-lab/zonas_replicas.csv`` (código y nombre)."""

ETIQUETAS_CLASE: dict[str, str] = {
    "0": "0: sin daño visible",
    "I": "I: fisuras finas apenas visibles (ancho menor de 0,2 mm)",
    "II": "II: grietas claras (ancho de 0,2 a 1 mm)",
    "III": "III: desprendimiento local del recubrimiento; grietas anchas (1 a 2 mm)",
    "IV": "IV: aplastamiento notable del concreto con el refuerzo expuesto (grietas de más de 2 mm)",
    "V": "V: pandeo del refuerzo, grietas en el núcleo o deformación visible del elemento",
}
"""Clases de daño de la JBDPA para elementos de concreto (Nakano et al. 2004)."""

ETIQUETAS_DIRECCION: dict[str, str] = {
    "X": "X (primera dirección principal)",
    "Y": "Y (segunda dirección principal, perpendicular a X)",
}

ETIQUETAS_NIVEL_NO_ESTRUCTURAL: dict[str, str] = {
    "ninguno": "Ninguno: sin daño no estructural",
    "leve": "Leve: fisuras o daños menores que no impiden el uso",
    "moderado": "Moderado: daños que exigen reparación o retiro de elementos",
    "severo": "Severo: elementos caídos o a punto de caer, o pérdida de función",
}

TIPOS_NO_ESTRUCTURAL: dict[str, str] = {
    "muro_divisorio": "Muro divisorio o de cerramiento no estructural",
    "antepecho_parapeto": "Antepecho, parapeto, cornisa o balcón",
    "cielo_raso": "Cielo raso o plafón",
    "revestimiento_fachada": "Enchape o revestimiento de fachada",
    "ventaneria": "Ventanería o vidrios",
    "cubierta": "Tejas o elementos de cubierta",
    "tanque_equipo": "Tanque elevado o equipo pesado",
    "instalaciones": "Instalaciones (agua, gas, electricidad o ductos)",
    "otro": "Otro elemento no estructural",
}

SERVICIOS: dict[str, str] = {
    "ninguno": "Ninguno: los servicios básicos funcionan",
    "agua": "Agua",
    "energia": "Energía eléctrica",
    "gas": "Gas",
    "alcantarillado": "Alcantarillado o sanitarios",
}
"""Servicios básicos (selección múltiple; «ninguno» es excluyente)."""

CATEGORIAS_PREVALENTES: dict[str, str] = {c: f"{c}: {NOMBRE_CATEGORIA[c]}" for c in ("C", "D")}

_TODOS_LOS_TIPOS = tuple(TIPOS_ELEMENTO)
_TIPOS_CONCRETO = (
    "columna_ductil",
    "columna_fragil",
    "columna_con_aletas",
    "muro_sin_columnas",
    "muro_con_columnas",
    "nudo",
)
TIPOS_POR_SISTEMA: dict[str, tuple[str, ...]] = {
    "portico_cr": _TIPOS_CONCRETO,
    "portico_cr_relleno": _TIPOS_CONCRETO + ("muro_relleno",),
    "muro_cr": _TIPOS_CONCRETO,
    "mamposteria_confinada": ("columna_ductil", "columna_fragil", "muro_mamposteria"),
    "mamposteria_no_reforzada": ("muro_mamposteria",),
    "acero": ("muro_relleno", "elemento_acero"),
    "madera": ("panel_madera",),
    "bahareque": ("panel_madera",),
    "tierra": ("muro_tierra",),
    "mixto": _TODOS_LOS_TIPOS,
}
"""Tipos de elemento que ofrece el formulario para cada sistema (filtro de la lista).

Son los mismos que acepta el control ``tipo_no_corresponde_al_sistema`` de
``coherencia`` (supuesto de laboratorio): el formulario no ofrece un tipo que el
motor marcaría ni oculta uno que el motor acepta. El motor lo vuelve a revisar
para los envíos que no vienen del formulario.
"""

LISTAS: dict[str, dict[str, str]] = {
    "roles": ROLES,
    "si_no": SI_NO,
    "departamentos": DEPARTAMENTOS,
    "municipios": {c: f"{m.nombre} ({c})" for c, m in MUNICIPIOS.items()},
    "usos": USOS,
    "sistemas": SISTEMAS,
    "epocas": EPOCAS,
    "zonas": ZONAS,
    "condiciones_prevalentes": CONDICIONES_PREVALENTES,
    "categorias_prevalentes": CATEGORIAS_PREVALENTES,
    "direcciones": {d: ETIQUETAS_DIRECCION[d] for d in DIRECCIONES},
    "tipos_elemento": TIPOS_ELEMENTO,
    "clases": {c: ETIQUETAS_CLASE[c] for c in CLASES},
    "tipos_no_estructural": TIPOS_NO_ESTRUCTURAL,
    "niveles_no_estructural": {n: ETIQUETAS_NIVEL_NO_ESTRUCTURAL[n] for n in NIVELES_NO_ESTRUCTURAL},
    "servicios": SERVICIOS,
}
"""Listas de opciones del formulario: nombre de la lista → {código: etiqueta}."""

# ---------------------------------------------------------------------------
# Hoja survey
# ---------------------------------------------------------------------------

COLUMNAS_SURVEY: tuple[str, ...] = (
    "type",
    "name",
    "label",
    "hint",
    "required",
    "required_message",
    "relevant",
    "constraint",
    "constraint_message",
    "choice_filter",
    "calculation",
    "trigger",
    "default",
    "appearance",
    "parameters",
)
COLUMNAS_CHOICES: tuple[str, ...] = ("list_name", "name", "label", "departamento", "zona", "sistemas")
COLUMNAS_SETTINGS: tuple[str, ...] = ("form_title", "form_id", "version", "instance_name")


def _fila(tipo: str, nombre: str = "", etiqueta: str = "", **columnas: str) -> dict[str, str]:
    fila = {"type": tipo, "name": nombre, "label": etiqueta}
    fila.update(columnas)
    return {k: v for k, v in fila.items() if v}


def _foto(nombre: str, etiqueta: str, **columnas: str) -> dict[str, str]:
    return _fila("image", nombre, etiqueta, parameters=PARAMETROS_FOTO, **columnas)


def _alguno_igual(campo: str, valores: tuple[str, ...]) -> str:
    """Expresión XPath «${campo} = 'v1' or ${campo} = 'v2' ...»."""
    return " or ".join(f"${{{campo}}} = '{v}'" for v in valores)


REQUERIDO_FOTO_ELEMENTO = _alguno_igual("clase", CLASES_CON_FOTO)
TIPOS_CON_RELACION_MURO_COLUMNA: tuple[str, ...] = ("muro_relleno", "muro_mamposteria")
"""En un sistema mixto, estos tipos de elemento hacen obligatoria la fotografía de la relación muro-columna."""
RELEVANTE_RELACION_MURO_COLUMNA = (
    _alguno_igual("sistema", SISTEMAS_CON_RELACION_MURO_COLUMNA)
    + " or (${sistema} = 'mixto' and count(${elementos}["
    + " or ".join(f"tipo = '{t}'" for t in TIPOS_CON_RELACION_MURO_COLUMNA)
    + "]) > 0)"
)
RELEVANTE_MEDIDA_INMEDIATA = (
    "${ne_riesgo_caida} = 'si' or ${ne_gas_electrico} = 'si' or ${ne_nivel} = 'severo'"
    " or count(${ne_elementos}[ne_nivel_elemento = 'severo']) > 0"
    " or (${ne_servicios} != '' and not(selected(${ne_servicios}, 'ninguno')))"
)
RESTRICCION_NIVEL_GLOBAL = (
    "not((. = 'ninguno' or . = 'leve' or . = 'moderado') and count(${ne_elementos}[ne_nivel_elemento = 'severo']) > 0)"
    " and not((. = 'ninguno' or . = 'leve') and count(${ne_elementos}[ne_nivel_elemento = 'moderado']) > 0)"
    " and not(. = 'ninguno' and count(${ne_elementos}[ne_nivel_elemento = 'leve']) > 0)"
)
"""El nivel global del daño no estructural no puede ser menor que el del elemento más dañado (el motor toma el mayor)."""
TIPOS_SIN_Q: tuple[str, ...] = ("nudo",)
"""Tipos que no entran en R (peso 0): la pregunta de Q no es relevante para ellos."""
SI = "yes"

SURVEY: list[dict[str, str]] = [
    _fila("start", "inicio"),
    _fila("end", "fin"),
    _fila("note", "aviso_laboratorio", AVISO_LABORATORIO),
    # -- evaluador -------------------------------------------------------------
    _fila("begin_group", "evaluador", "Evaluador"),
    _fila(
        "text",
        "evaluador_id",
        "Identificación del evaluador",
        hint="Código que asigna el equipo, p. ej. EV-01. No escriba el número de documento.",
        required=SI,
    ),
    _fila("text", "evaluador_nombre", "Nombre del evaluador", required=SI),
    _fila(
        "select_one roles",
        "rol",
        "Rol",
        hint="La ficha la firma un ingeniero con matrícula profesional.",
        required=SI,
    ),
    _fila(
        "text",
        "matricula",
        "Matrícula profesional",
        relevant="${rol} = 'ingeniero'",
        required=SI,
        required_message="El ingeniero que firma la ficha debe registrar su matrícula.",
    ),
    _fila("text", "entidad", "Entidad", hint="Entidad o grupo al que pertenece."),
    _fila("end_group"),
    # -- edificación -----------------------------------------------------------
    _fila("begin_group", "edificacion", "Edificación"),
    _fila(
        "text",
        "edificacion_id",
        "Identificador persistente de la edificación",
        hint="No cambia entre eventos: código del inventario o el que asigna la plataforma, p. ej. EDI-27001-0001.",
        required=SI,
    ),
    _fila("text", "edificacion_nombre", "Nombre o dirección de la edificación", required=SI),
    _fila("select_one departamentos", "departamento", "Departamento", required=SI),
    _fila(
        "select_one municipios",
        "municipio",
        "Municipio (código DIVIPOLA)",
        required=SI,
        choice_filter="departamento = ${departamento}",
    ),
    _fila("select_one usos", "uso", "Uso", required=SI),
    _fila("select_one sistemas", "sistema", "Sistema estructural", required=SI),
    _fila(
        "text",
        "taxonomia_gem",
        "Taxonomía GEM",
        hint="Cadena de la taxonomía de edificaciones del GEM, p. ej. CR+CIP/LFM/HEX:3.",
        required=SI,
    ),
    _fila(
        "integer",
        "pisos",
        "Número de pisos",
        required=SI,
        constraint=f". >= 1 and . <= {PISOS_MAX}",
        constraint_message=f"Entre 1 y {PISOS_MAX} pisos.",
    ),
    _fila("select_one epocas", "epoca", "Época de construcción", required=SI),
    _fila(
        "geopoint",
        "ubicacion",
        "Ubicación",
        hint="Tome el punto frente al acceso principal (grados decimales; MAGNA-SIRGAS, tratado como WGS 84).",
        required=SI,
    ),
    _foto("foto_fachada", "Fotografía general de la fachada", required=SI),
    _foto(
        "foto_relacion_muro_columna",
        "Fotografía de la relación muro-columna",
        hint="Muestre cómo se unen muros y columnas (relleno o confinamiento): de eso depende el tipo de elemento.",
        relevant=RELEVANTE_RELACION_MURO_COLUMNA,
        required=SI,
        required_message="En pórticos con relleno, mampostería confinada o sistemas mixtos con muros de relleno o de "
        "mampostería, la fotografía de la relación muro-columna es obligatoria.",
    ),
    _fila("end_group"),
    # -- evento y zona de réplicas ---------------------------------------------
    _fila("begin_group", "evento", "Evento y zona de réplicas"),
    _fila(
        "text",
        "evento_id",
        "Evento sísmico (identificador del SGC)",
        required=SI,
        default=EVENTO_POR_DEFECTO,
    ),
    _fila(
        "date",
        "fecha_inspeccion",
        "Fecha de la inspección",
        required=SI,
        default="today()",
        constraint=". <= today()",
        constraint_message="La fecha no puede ser posterior a hoy.",
    ),
    _fila(
        "select_one zonas",
        "zona_replicas",
        "Zona de réplicas",
        hint=(
            "Se llena sola con la zona del municipio. El nivel de réplicas lo fija el equipo "
            "y lo aplica la plataforma; cambie la zona solo si el equipo lo indica."
        ),
        trigger="${municipio}",
        calculation="instance('municipios')/root/item[name = ${municipio}]/zona",
    ),
    _fila("end_group"),
    # -- condiciones que prevalecen --------------------------------------------
    _fila("begin_group", "condiciones", "Condiciones que prevalecen"),
    _fila(
        "note",
        "nota_prevalentes",
        "Revise: inclinación; asentamientos, cimentación o terreno inestable; daño grave en escaleras "
        "o salidas; vecina que puede caer; mecanismos fuera del plano en muros portantes; colapso total "
        "o parcial. Cada una fija por sí sola la categoría C o D, con independencia de R.",
    ),
    _fila("select_one si_no", "hay_prevalentes", "¿Hay alguna condición que prevalece?", required=SI),
    _fila(
        "begin_repeat",
        "prevalentes",
        "Condición que prevalece",
        relevant="${hay_prevalentes} = 'si'",
    ),
    _fila("select_one condiciones_prevalentes", "prevalente_codigo", "Condición", required=SI),
    _fila(
        "select_one categorias_prevalentes",
        "prevalente_categoria",
        "Categoría que fija",
        required=SI,
        constraint="${prevalente_codigo} != 'colapso_parcial' or . = 'D'",
        constraint_message="El colapso total o parcial fija siempre la categoría D.",
    ),
    _fila("text", "prevalente_descripcion", "Descripción"),
    _foto("prevalente_foto", "Fotografía de la condición", required=SI),
    _fila("end_repeat"),
    _fila("end_group"),
    # -- elementos estructurales -----------------------------------------------
    _fila("begin_repeat", "elementos", "Elemento estructural"),
    _fila(
        "integer",
        "piso",
        "Piso",
        required=SI,
        constraint=". >= 1 and . <= ${pisos}",
        constraint_message="El piso debe estar entre 1 y el número de pisos de la edificación.",
    ),
    _fila("select_one direcciones", "direccion", "Dirección principal", required=SI),
    _fila(
        "text",
        "etiqueta",
        "Eje o rótulo del elemento",
        hint="P. ej. C-A1. Si lo deja vacío, el elemento se numera por su orden de registro.",
    ),
    _fila(
        "select_one tipos_elemento",
        "tipo",
        "Tipo de elemento",
        required=SI,
        choice_filter="selected(sistemas, ${sistema})",
    ),
    _fila(
        "select_one clases",
        "clase",
        "Clase de daño",
        hint=(
            "Definiciones de la guía japonesa (JBDPA) para concreto; en otros materiales use la "
            f"descripción equivalente del protocolo. Fotografía obligatoria desde la clase {CLASE_MIN_FOTO}."
        ),
        required=SI,
    ),
    _fila(
        "decimal",
        "q",
        "Aporte a la resistencia del piso, Q (opcional)",
        hint="Déjelo vacío para usar el peso por tipo de la tabla (índice de resistencia normalizado de la JBDPA).",
        relevant=" and ".join(f"${{tipo}} != '{t}'" for t in TIPOS_SIN_Q),
        constraint=". >= 0",
        constraint_message="Q no puede ser negativo.",
    ),
    _foto(
        "foto",
        "Fotografía del daño",
        required=REQUERIDO_FOTO_ELEMENTO,
        required_message=f"La fotografía es obligatoria para la clase {CLASE_MIN_FOTO} o mayor.",
    ),
    _foto("foto_detalle", "Fotografía de detalle (opcional)"),
    _fila("text", "observaciones_elemento", "Observaciones del elemento"),
    _fila("end_repeat"),
    # -- módulo no estructural -------------------------------------------------
    _fila("begin_group", "no_estructural", "Daño no estructural y riesgos de caída"),
    _fila("begin_repeat", "ne_elementos", "Elemento no estructural"),
    _fila("select_one tipos_no_estructural", "ne_tipo", "Elemento", required=SI),
    _fila("select_one niveles_no_estructural", "ne_nivel_elemento", "Nivel de daño", required=SI),
    _fila("select_one si_no", "ne_riesgo_caida_elemento", "¿Puede caer?", required=SI),
    _foto(
        "ne_foto_elemento",
        "Fotografía del elemento",
        required="${ne_riesgo_caida_elemento} = 'si'",
        required_message="La fotografía es obligatoria si el elemento puede caer.",
    ),
    _fila("end_repeat"),
    _fila(
        "select_one si_no",
        "ne_riesgo_caida",
        "¿Hay riesgo de caída de elementos?",
        required=SI,
        constraint=". = 'si' or count(${ne_elementos}[ne_riesgo_caida_elemento = 'si']) = 0",
        constraint_message="Registró un elemento que puede caer: la respuesta debe ser Sí.",
    ),
    _fila(
        "select_one si_no",
        "ne_area_aislable",
        "¿El área de caída puede aislarse y las salidas quedan libres?",
        relevant="${ne_riesgo_caida} = 'si'",
        required=SI,
    ),
    _fila("select_one si_no", "ne_gas_electrico", "¿Hay fuga de gas o riesgo eléctrico?", required=SI),
    _fila(
        "select_one niveles_no_estructural",
        "ne_nivel",
        "Nivel global del daño no estructural",
        required=SI,
        constraint=RESTRICCION_NIVEL_GLOBAL,
        constraint_message="El nivel global no puede ser menor que el del elemento no estructural más dañado.",
    ),
    _fila(
        "select_multiple servicios",
        "ne_servicios",
        "Servicios básicos perdidos",
        required=SI,
        constraint="not(selected(., 'ninguno') and count-selected(.) > 1)",
        constraint_message="«Ninguno» no puede marcarse junto con otros servicios.",
    ),
    _fila(
        "text",
        "ne_medida_inmediata",
        "Medida inmediata",
        hint=(
            "Qué debe hacerse para volver a la ocupación normal si la causa es solo no estructural "
            "(p. ej. retirar el antepecho suelto, cortar el gas). La vuelta a A se verifica y se cierra en la plataforma."
        ),
        relevant=RELEVANTE_MEDIDA_INMEDIATA,
        required=SI,
    ),
    _foto(
        "ne_foto",
        "Fotografía del riesgo no estructural",
        relevant="${ne_riesgo_caida} = 'si'",
        required=SI,
    ),
    _fila("end_group"),
    # -- cierre ----------------------------------------------------------------
    _fila("text", "observaciones", "Observaciones generales", appearance="multiline"),
]
"""Filas de la hoja ``survey`` (columnas de ``COLUMNAS_SURVEY``)."""


def _filas_choices() -> list[dict[str, str]]:
    extras: dict[str, dict[str, dict[str, str]]] = {
        "municipios": {
            "departamento": {c: m.departamento for c, m in MUNICIPIOS.items()},
            "zona": {c: m.zona for c, m in MUNICIPIOS.items()},
        },
        "tipos_elemento": {
            "sistemas": {
                t: " ".join(s for s, tipos in TIPOS_POR_SISTEMA.items() if t in tipos) for t in TIPOS_ELEMENTO
            },
        },
    }
    filas: list[dict[str, str]] = []
    for lista, opciones_lista in LISTAS.items():
        for codigo, etiqueta in opciones_lista.items():
            fila = {"list_name": lista, "name": codigo, "label": etiqueta}
            for columna, valores in extras.get(lista, {}).items():
                if valores.get(codigo):
                    fila[columna] = valores[codigo]
            filas.append(fila)
    return filas


CHOICES: list[dict[str, str]] = _filas_choices()
"""Filas de la hoja ``choices`` (columnas de ``COLUMNAS_CHOICES``)."""

SETTINGS: dict[str, str] = {
    "form_title": TITULO_FORMULARIO,
    "form_id": FORM_ID,
    "version": VERSION_FORMULARIO,
    "instance_name": "concat(${edificacion_id}, ' ', ${fecha_inspeccion})",
}
"""Fila de la hoja ``settings``."""

# ---------------------------------------------------------------------------
# Consultas sobre la especificación
# ---------------------------------------------------------------------------

_FIN_DE_BLOQUE = ("end_group", "end group", "end_repeat", "end repeat")


def opciones(lista: str) -> tuple[str, ...]:
    """Códigos de una lista de opciones, en el orden del formulario."""
    return tuple(LISTAS[lista])


def campos() -> dict[str, dict[str, Any]]:
    """Campos del formulario por nombre (los nombres son únicos en todo el formulario).

    Cada entrada tiene ``tipo`` (tipo XLSForm sin la lista: ``text``,
    ``select_one``, ``image``...; ``group`` o ``repeat`` para los bloques),
    ``lista`` y ``opciones`` (de los ``select_one``/``select_multiple``),
    ``grupo`` (bloque que lo contiene, ``None`` en la raíz), ``repeticion``
    (repetición más cercana que lo contiene), ``ruta`` (``grupo/.../nombre``,
    sin la raíz del XForm) y las columnas ``obligatorio``, ``relevante``,
    ``restriccion``, ``filtro``, ``calculo``, ``parametros`` y ``etiqueta``.
    """
    resultado: dict[str, dict[str, Any]] = {}
    pila: list[tuple[str, str]] = []
    for fila in SURVEY:
        tipo_completo = fila["type"].strip()
        if tipo_completo in _FIN_DE_BLOQUE:
            pila.pop()
            continue
        partes = tipo_completo.split()
        base = partes[0]
        tipo = {"begin_group": "group", "begin_repeat": "repeat"}.get(base, base)
        lista = partes[1] if base in ("select_one", "select_multiple") else None
        nombre = fila["name"]
        if nombre in resultado:
            raise ValueError(f"Nombre de campo repetido en el formulario: {nombre!r}")
        resultado[nombre] = {
            "tipo": tipo,
            "lista": lista,
            "opciones": opciones(lista) if lista else (),
            "grupo": pila[-1][1] if pila else None,
            "repeticion": next((n for k, n in reversed(pila) if k == "repeat"), None),
            "ruta": "/".join([n for _, n in pila] + [nombre]),
            "etiqueta": fila.get("label", ""),
            "obligatorio": fila.get("required", ""),
            "relevante": fila.get("relevant", ""),
            "restriccion": fila.get("constraint", ""),
            "filtro": fila.get("choice_filter", ""),
            "calculo": fila.get("calculation", ""),
            "parametros": fila.get("parameters", ""),
        }
        if tipo in ("group", "repeat"):
            pila.append((tipo, nombre))
    if pila:
        raise ValueError(f"Bloques sin cerrar en el formulario: {pila}")
    return resultado


# ---------------------------------------------------------------------------
# Construcción del XLSForm y del XForm
# ---------------------------------------------------------------------------

_ANCHOS = {"type": 34, "name": 28, "label": 60, "hint": 50, "list_name": 24, "form_title": 60}


def _escribir_hoja(hoja: Any, columnas: tuple[str, ...], filas: list[dict[str, str]], negrita: Any) -> None:
    from openpyxl.utils import get_column_letter

    for j, columna in enumerate(columnas, start=1):
        celda = hoja.cell(row=1, column=j, value=columna)
        celda.font = negrita
        hoja.column_dimensions[get_column_letter(j)].width = _ANCHOS.get(columna, 26)
    for i, fila in enumerate(filas, start=2):
        for j, columna in enumerate(columnas, start=1):
            valor = fila.get(columna, "")
            if not valor:
                continue
            celda = hoja.cell(row=i, column=j, value=str(valor))
            celda.data_type = "s"  # nunca fórmula, aunque el texto empiece por «=»
    hoja.freeze_panes = "A2"


def construir_xlsform(ruta: Path) -> Path:
    """Escribe el XLSForm (hojas ``survey``, ``choices`` y ``settings``) con openpyxl."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError as exc:  # depende del entorno
        raise ImportError("construir_xlsform necesita openpyxl (no está instalado)") from exc
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    libro = Workbook()
    negrita = Font(bold=True)
    hoja = libro.active
    hoja.title = "survey"
    _escribir_hoja(hoja, COLUMNAS_SURVEY, SURVEY, negrita)
    _escribir_hoja(libro.create_sheet("choices"), COLUMNAS_CHOICES, CHOICES, negrita)
    _escribir_hoja(libro.create_sheet("settings"), COLUMNAS_SETTINGS, [SETTINGS], negrita)
    libro.properties.creator = "pre-CaRe v0-lab"
    libro.properties.title = TITULO_FORMULARIO
    libro.save(ruta)
    return ruta


def convertir_xform(ruta_xlsx: Path, ruta_xml: Path, *, avisos: list[str] | None = None) -> bool:
    """Convierte el XLSForm en XForm con pyxform; ``False`` si pyxform no está instalado.

    Los errores de pyxform (``PyXFormError``) se propagan: indican un formulario
    mal especificado. Si se pasa ``avisos``, se le agregan las advertencias de
    pyxform.
    """
    try:
        from pyxform.xls2xform import convert
    except ImportError:
        return False
    advertencias: list[str] = []
    resultado = convert(xlsform=str(ruta_xlsx), warnings=advertencias, pretty_print=True)
    ruta_xml = Path(ruta_xml)
    ruta_xml.parent.mkdir(parents=True, exist_ok=True)
    texto = resultado.xform if resultado.xform.endswith("\n") else resultado.xform + "\n"
    ruta_xml.write_text(texto, encoding="utf-8", newline="\n")
    if avisos is not None:
        avisos.extend(advertencias)
    return True


def generar(directorio: Path | None = None) -> dict[str, Path | None]:
    """Genera ``care_v0lab.xlsx`` y, si hay pyxform, ``care_v0lab.xml`` en ``directorio``."""
    directorio = Path(directorio) if directorio is not None else DIRECTORIO_FORMULARIO
    ruta_xlsx = construir_xlsform(directorio / f"{FORM_ID}.xlsx")
    ruta_xml = directorio / f"{FORM_ID}.xml"
    return {"xlsx": ruta_xlsx, "xml": ruta_xml if convertir_xform(ruta_xlsx, ruta_xml) else None}


def main(argv: list[str] | None = None) -> int:
    """``python -m precare.formulario [directorio]``: genera el XLSForm y el XForm."""
    argv = sys.argv[1:] if argv is None else argv
    rutas = generar(Path(argv[0]) if argv else None)
    print(f"XLSForm: {rutas['xlsx']}")
    print(f"XForm:   {rutas['xml'] if rutas['xml'] else 'no generado (falta pyxform)'}")
    return 0


__all__ = [
    "FORM_ID",
    "VERSION_FORMULARIO",
    "MUNICIPIOS",
    "DEPARTAMENTOS",
    "ZONAS",
    "ROLES",
    "LISTAS",
    "TIPOS_POR_SISTEMA",
    "SURVEY",
    "CHOICES",
    "SETTINGS",
    "opciones",
    "campos",
    "construir_xlsform",
    "convertir_xform",
    "generar",
]

if __name__ == "__main__":
    raise SystemExit(main())
