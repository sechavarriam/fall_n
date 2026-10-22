# SPDX-License-Identifier: GPL-3.0-or-later
"""Modelo de datos del prototipo pre-CaRe (versión de laboratorio v0-lab).

Es el contrato que comparten todos los módulos del integrador: la captura lo
llena a partir del envío del formulario, el motor de cálculo lo lee y devuelve
un ``Resultado``, y la plataforma y los documentos lo consumen. Las entidades
siguen el modelo de datos simplificado del documento técnico de la propuesta
(edificación, inspección, elemento evaluado, evidencia, ficha de decisión...).

Convenciones:
- Las clases de daño estructural son "0" (sin daño), "I", "II", "III", "IV" y
  "V", como en la guía japonesa JBDPA (Nakano et al. 2004, Ec. 3).
- Las categorías de decisión son "A" < "B" < "C" < "D" (de menos a más
  restrictiva); ``mas_restrictiva`` aplica la regla de que prevalece la más
  restrictiva.
- Las fechas van en ISO 8601 y las coordenadas en grados decimales del marco
  MAGNA-SIRGAS (EPSG:4686), que para GeoJSON se tratan como WGS 84.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Vocabularios controlados
# ---------------------------------------------------------------------------

CLASES: tuple[str, ...] = ("0", "I", "II", "III", "IV", "V")
"""Clases de daño estructural por elemento; "0" significa sin daño."""

CATEGORIAS: tuple[str, ...] = ("A", "B", "C", "D")
ORDEN_CATEGORIA: dict[str, int] = {c: i for i, c in enumerate(CATEGORIAS)}

NOMBRE_CATEGORIA: dict[str, str] = {
    "A": "Ocupación normal",
    "B": "Ocupación restringida",
    "C": "Evacuación temporal y apuntalamiento",
    "D": "No ocupar",
}

DIRECCIONES: tuple[str, ...] = ("X", "Y")
NIVELES_REPLICAS: tuple[str, ...] = ("bajo", "medio", "alto")
NIVELES_NO_ESTRUCTURAL: tuple[str, ...] = ("ninguno", "leve", "moderado", "severo")
PRIORIDADES: tuple[str, ...] = ("baja", "media", "alta")
SEVERIDADES_ALERTA: tuple[str, ...] = ("informativa", "advertencia", "bloqueante")

USOS: dict[str, str] = {
    "educativa": "Sede educativa",
    "salud": "Centro de salud",
    "publica": "Edificio público",
    "vivienda": "Vivienda",
    "comercio": "Comercio u oficinas",
    "otro": "Otro uso",
}
USOS_ESENCIALES: frozenset[str] = frozenset({"educativa", "salud"})

SISTEMAS: dict[str, str] = {
    "portico_cr": "Pórtico de concreto reforzado",
    "portico_cr_relleno": "Pórtico de concreto reforzado con muros de relleno",
    "muro_cr": "Muros de concreto reforzado",
    "mamposteria_confinada": "Mampostería confinada",
    "mamposteria_no_reforzada": "Mampostería no reforzada o parcialmente reforzada",
    "acero": "Acero",
    "madera": "Madera",
    "bahareque": "Bahareque (incluido el encementado)",
    "tierra": "Tapia pisada y adobe",
    "mixto": "Sistema mixto",
}

EPOCAS: dict[str, str] = {
    "pre1984": "Anterior al código de 1984",
    "ccsr84": "Código de 1984",
    "nsr98": "NSR-98",
    "nsr10": "NSR-10",
    "desconocida": "Desconocida",
}

TIPOS_ELEMENTO: dict[str, str] = {
    "columna_ductil": "Columna dúctil",
    "columna_fragil": "Columna frágil (corta o con confinamiento deficiente)",
    "columna_con_aletas": "Columna con aletas de muro",
    "muro_sin_columnas": "Muro de concreto sin columnas de borde",
    "muro_con_columnas": "Muro de concreto con columnas de borde",
    "muro_relleno": "Muro de relleno (daño en el plano)",
    "muro_mamposteria": "Muro o machón de mampostería",
    "elemento_acero": "Columna, arriostramiento o conexión de acero",
    "panel_madera": "Panel de madera o bahareque y sus conexiones",
    "muro_tierra": "Muro de tapia o adobe",
    "nudo": "Nudo viga-columna (se registra, no entra en R)",
}

CONDICIONES_PREVALENTES: dict[str, str] = {
    "inclinacion": "Inclinación visible de la edificación o de alguno de sus pisos",
    "cimentacion_terreno": "Asentamientos, daño en la cimentación o inestabilidad del terreno",
    "escaleras_salidas": "Daño grave en escaleras o salidas",
    "vecina_puede_caer": "Edificación vecina que puede caer sobre la evaluada",
    "fuera_del_plano": "Mecanismo fuera del plano en muros portantes",
    "colapso_parcial": "Colapso total o parcial",
}


def mas_restrictiva(*categorias: str | None) -> str | None:
    """Devuelve la categoría más restrictiva entre las dadas (ignora ``None``)."""
    validas = [c for c in categorias if c is not None]
    if not validas:
        return None
    for c in validas:
        if c not in ORDEN_CATEGORIA:
            raise ValueError(f"Categoría desconocida: {c!r}")
    return max(validas, key=ORDEN_CATEGORIA.__getitem__)


# ---------------------------------------------------------------------------
# Entidades de entrada (lo que llega del formulario de campo)
# ---------------------------------------------------------------------------


@dataclass
class Elemento:
    """Elemento que carga, inspeccionado en un piso y una dirección."""

    id: str
    piso: int
    direccion: str
    tipo: str
    clase: str
    q: float | None = None
    """Aporte del elemento a la resistencia del piso; ``None`` usa el peso por tipo."""
    fotos: list[str] = field(default_factory=list)
    observaciones: str = ""


@dataclass
class CondicionPrevalente:
    """Condición que fija la categoría con independencia de R (C o D)."""

    codigo: str
    categoria: str
    descripcion: str = ""
    fotos: list[str] = field(default_factory=list)


@dataclass
class ElementoNoEstructural:
    tipo: str
    nivel: str
    riesgo_caida: bool = False
    fotos: list[str] = field(default_factory=list)


@dataclass
class NoEstructural:
    """Resultado del módulo de daño no estructural."""

    elementos: list[ElementoNoEstructural] = field(default_factory=list)
    riesgo_caida: bool = False
    area_aislable: bool = False
    """El área de caída puede aislarse y las salidas quedan libres."""
    gas_o_electrico: bool = False
    nivel: str = "ninguno"
    perdida_servicios: bool = False
    medida_inmediata: str = ""
    fotos: list[str] = field(default_factory=list)


@dataclass
class Edificacion:
    id: str
    """Identificador persistente de la edificación (no cambia entre eventos)."""
    nombre: str
    municipio_divipola: str
    municipio: str
    departamento: str
    uso: str
    sistema: str
    taxonomia_gem: str
    pisos: int
    epoca: str
    lat: float
    lon: float

    @property
    def esencial(self) -> bool:
        return self.uso in USOS_ESENCIALES


@dataclass
class Evaluador:
    id: str
    nombre: str
    rol: str
    """"evaluador", "ingeniero" (firma la ficha) o "revisor" (segundo nivel)."""
    matricula: str | None = None
    entidad: str = ""


@dataclass
class Inspeccion:
    id: str
    edificacion: Edificacion
    evaluador: Evaluador
    evento_id: str
    fecha: str
    zona_replicas: str
    elementos: list[Elemento] = field(default_factory=list)
    prevalentes: list[CondicionPrevalente] = field(default_factory=list)
    no_estructural: NoEstructural = field(default_factory=NoEstructural)
    fotos_generales: dict[str, list[str]] = field(default_factory=dict)
    """Fotografías por propósito, p. ej. {"relacion_muro_columna": [...]}."""
    version_formulario: str = ""
    observaciones: str = ""
    origen: str = "odk"

    def huella(self) -> str:
        """SHA-256 del contenido canónico de la inspección (trazabilidad)."""
        texto = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(texto.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Entidades de salida (ficha de decisión)
# ---------------------------------------------------------------------------


@dataclass
class Alerta:
    codigo: str
    severidad: str
    mensaje: str
    referencia: str = ""


@dataclass
class ResultadoPiso:
    piso: int
    direccion: str
    r: float
    n_elementos: int
    q_total: float


@dataclass
class Resultado:
    """Ficha de decisión calculada para una inspección."""

    inspeccion_id: str
    edificacion_id: str
    r_min: float | None
    piso_critico: int | None
    direccion_critica: str | None
    r_por_piso: list[ResultadoPiso]
    banda: str
    """"leve", "ligero", "moderado", "severo", "colapso" o "sin_r"."""
    nivel_replicas: str
    categoria_r: str | None
    categoria_prevalentes: str | None
    categoria_no_estructural: str | None
    categoria: str
    causa: str
    """Qué determinó la categoría final: "R", "prevalente", "no_estructural" o "margen_tipologia"."""
    prioridad: str
    medida_inmediata: str
    alertas: list[Alerta]
    requiere_segundo_nivel: bool
    aviso_provisional: bool
    estado: str
    """"en_revision" (pendiente de segundo nivel) o "emitida"."""
    version_protocolo: str
    version_tablas: str
    calculado_en: str
    huella_entrada: str
    explicacion: list[str] = field(default_factory=list)
    """Pasos de la regla, en lenguaje claro, para la ficha y el informe."""

    def a_dict(self) -> dict[str, Any]:
        return asdict(self)
