# SPDX-License-Identifier: GPL-3.0-or-later
"""Nivel de réplicas por zona con el modelo de Reasenberg y Jones (1989).

Referencia: Reasenberg, P. A. y Jones, L. M. (1989). Earthquake hazard after a
mainshock in California. Science 243(4895), 1173-1176.
doi:10.1126/science.243.4895.1173

Modelo. La tasa de réplicas de magnitud M o mayor, t días después de un sismo
principal de magnitud Mm, combina la ley de Gutenberg-Richter con la ley de
Omori modificada:

    tasa(t, M) = 10^(a + b (Mm - M)) (t + c)^(-p)        [réplicas por día]

El número esperado de réplicas entre t1 y t2 es la integral de la tasa, que
tiene forma cerrada:

    p != 1:  N = 10^(a + b (Mm - M)) [(t2 + c)^(1 - p) - (t1 + c)^(1 - p)] / (1 - p)
    p  = 1:  N = 10^(a + b (Mm - M)) ln[(t2 + c) / (t1 + c)]

Como las réplicas se tratan como un proceso de Poisson no homogéneo, la
probabilidad de al menos una réplica en [t1, t2] es P = 1 - exp(-N).

Uso en CaRe. El nivel de réplicas de cada zona (alto, medio o bajo) lo fija el
equipo y la aplicación lo usa de forma automática; el evaluador no calcula
probabilidades. En el laboratorio el nivel sale de
``care/tablas/v0-lab/zonas_replicas.csv``: probabilidad de al menos una réplica
de magnitud ``m_referencia`` o mayor en los ``ventana_dias`` días siguientes a
la fecha de la inspección (t1 = días completos desde el sismo principal y
t2 = t1 + ``ventana_dias``); alto si P >= ``umbral_alto``, medio si
P >= ``umbral_medio`` y bajo en otro caso. Las zonas en modo ``manual`` (el
enjambre del Chocó, que se modela aparte) toman el nivel que fija la tabla.
Con p > 0 la tasa decae con el tiempo, de modo que el nivel calculado de una
zona nunca sube al pasar los días; una réplica fuerte obliga a actualizar la
tabla.

Verificación independiente. ``numero_esperado_numerico`` integra la tasa con
la regla de Simpson en una malla logarítmica (no usa la primitiva) y
``simular_probabilidad`` estima P por Monte Carlo con el método de
adelgazamiento de Lewis, P. A. W. y Shedler, G. S. (1979), Simulation of
nonhomogeneous Poisson processes by thinning, Naval Research Logistics
Quarterly 26(3), 403-413, que también se limita a evaluar la tasa.

Prototipo de laboratorio: a = -1,67; b = 0,91; p = 1,08 y c = 0,05 días son
los parámetros genéricos de California del artículo citado. No están
calibrados para Colombia y los niveles que resultan no son un pronóstico de
réplicas.
"""

from __future__ import annotations

import csv
import math
import numbers
import random
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from .modelo import NIVELES_REPLICAS
from .tablas import DIRECTORIO_TABLAS, VERSION_POR_DEFECTO, ErrorTablas

NOMBRE_TABLA_ZONAS = "zonas_replicas.csv"
RUTA_ZONAS_POR_DEFECTO: Path = DIRECTORIO_TABLAS / VERSION_POR_DEFECTO / NOMBRE_TABLA_ZONAS
"""Tabla de zonas de la versión por defecto (``care/tablas/v0-lab/zonas_replicas.csv``)."""

COLUMNAS_ZONAS: tuple[str, ...] = (
    "zona_id",
    "nombre",
    "municipios_divipola",
    "evento_id",
    "magnitud_principal",
    "fecha_principal",
    "a",
    "b",
    "p",
    "c",
    "m_referencia",
    "ventana_dias",
    "modo",
    "nivel_manual",
    "umbral_alto",
    "umbral_medio",
)
MODOS_ZONA: tuple[str, ...] = ("rj", "manual")
"""``rj``: nivel calculado con Reasenberg y Jones; ``manual``: nivel fijado en la tabla."""

REFERENCIA_RJ = (
    "Reasenberg, P. A. y Jones, L. M. (1989). Earthquake hazard after a mainshock in California. "
    "Science 243(4895), 1173-1176. doi:10.1126/science.243.4895.1173"
)
NOTA_LABORATORIO = (
    "Prototipo de laboratorio: parámetros genéricos de California (Reasenberg y Jones 1989), "
    "no calibrados para Colombia; el nivel no es un pronóstico de réplicas."
)


# ---------------------------------------------------------------------------
# Modelo de Reasenberg y Jones
# ---------------------------------------------------------------------------


def _es_numero(valor: Any) -> bool:
    tipo = type(valor)
    if tipo is float or tipo is int:  # camino rápido para los casos comunes
        return math.isfinite(valor)
    return isinstance(valor, numbers.Real) and not isinstance(valor, bool) and math.isfinite(valor)


def _es_entero(valor: Any) -> bool:
    return isinstance(valor, numbers.Integral) and not isinstance(valor, bool)


@dataclass(frozen=True)
class ParametrosRJ:
    """Parámetros del modelo de Reasenberg y Jones (1989); ``c`` va en días."""

    a: float
    b: float
    p: float
    c: float

    def __post_init__(self) -> None:
        for nombre in ("a", "b", "p", "c"):
            valor = getattr(self, nombre)
            if not _es_numero(valor):
                raise ValueError(
                    f"El parámetro {nombre} de Reasenberg y Jones debe ser un número finito; recibido {valor!r}"
                )
        if self.c <= 0.0:
            raise ValueError(
                f"El parámetro c debe ser positivo (en días) para que la tasa sea finita en t = 0; recibido {self.c!r}"
            )

    def a_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b, "p": self.p, "c": self.c}


PARAMETROS_GENERICOS = ParametrosRJ(a=-1.67, b=0.91, p=1.08, c=0.05)
"""Parámetros genéricos de California publicados por Reasenberg y Jones (1989)."""


def _factor_magnitud(m: float, mm: float, par: ParametrosRJ) -> float:
    """10^(a + b (mm - m)): tasa de réplicas de magnitud m o mayor cuando t + c = 1 día."""
    if not (_es_numero(m) and _es_numero(mm)):
        raise ValueError(f"Las magnitudes deben ser números finitos; recibido m={m!r}, mm={mm!r}")
    return 10.0 ** (par.a + par.b * (mm - m))


def _validar_intervalo(t1: float, t2: float) -> None:
    for nombre, valor in (("t1", t1), ("t2", t2)):
        if not _es_numero(valor):
            raise ValueError(f"{nombre} debe ser un número finito de días; recibido {valor!r}")
    if t1 < 0.0:
        raise ValueError(
            f"t1 = {t1} días es anterior al sismo principal: el tiempo se mide en días desde el sismo y debe ser >= 0"
        )
    if t2 < t1:
        raise ValueError(f"Intervalo invertido: t2 = {t2} es menor que t1 = {t1}")


def tasa(t_dias: float, m: float, mm: float, par: ParametrosRJ) -> float:
    """Réplicas por día de magnitud ``m`` o mayor, ``t_dias`` días después de un principal de magnitud ``mm``.

    tasa = 10^(a + b (mm - m)) (t + c)^(-p)
    """
    if not _es_numero(t_dias) or t_dias < 0.0:
        raise ValueError(
            f"El tiempo se mide en días desde el sismo principal y debe ser >= 0; recibido {t_dias!r}"
        )
    return _omori(t_dias, _factor_magnitud(m, mm, par), par)


def _omori(t: float, factor: float, par: ParametrosRJ) -> float:
    """factor (t + c)^(-p): la tasa con el factor de magnitud ya calculado y los argumentos ya revisados."""
    return factor * (t + par.c) ** (-par.p)


def _integral_omori(t1: float, t2: float, p: float, c: float) -> float:
    """Integral de (t + c)^(-p) entre t1 y t2, en forma cerrada.

    Para p != 1, [(t2 + c)^(1-p) - (t1 + c)^(1-p)] / (1 - p) se evalúa como
    (t1 + c)^(1-p) expm1((1 - p) L) / (1 - p), con L = ln[(t2 + c) / (t1 + c)]:
    es la misma expresión, sin la cancelación numérica cuando p se acerca a 1.
    Para p = 1 la integral es L.
    """
    log_cociente = math.log1p((t2 - t1) / (t1 + c))
    q = 1.0 - p
    if q == 0.0:
        return log_cociente
    return math.exp(q * math.log(t1 + c)) * math.expm1(q * log_cociente) / q


def numero_esperado(t1: float, t2: float, m: float, mm: float, par: ParametrosRJ) -> float:
    """Número esperado de réplicas de magnitud ``m`` o mayor entre ``t1`` y ``t2`` días (forma cerrada)."""
    _validar_intervalo(t1, t2)
    factor = _factor_magnitud(m, mm, par)
    if t2 == t1:
        return 0.0
    return factor * _integral_omori(float(t1), float(t2), par.p, par.c)


def numero_esperado_numerico(
    t1: float, t2: float, m: float, mm: float, par: ParametrosRJ, n: int = 2000
) -> float:
    """Número esperado por integración numérica de ``tasa``, independiente de la forma cerrada.

    Regla de Simpson compuesta con ``n`` subintervalos (si ``n`` es impar se usa
    n + 1) en la variable u = ln(t + c), es decir, en una malla logarítmica del
    tiempo: N = integral de tasa(t) (t + c) du entre ln(t1 + c) y ln(t2 + c).
    La malla concentra los nodos al comienzo, donde la tasa cambia más rápido.
    """
    _validar_intervalo(t1, t2)
    factor = _factor_magnitud(m, mm, par)
    if not _es_entero(n) or n < 2:
        raise ValueError(f"n debe ser un entero >= 2; recibido {n!r}")
    n = int(n)
    if n % 2:
        n += 1
    if t2 == t1:
        return 0.0
    u1 = math.log(t1 + par.c)
    u2 = math.log(t2 + par.c)
    h = (u2 - u1) / n
    suma = 0.0
    for i in range(n + 1):
        if i == 0:
            t = float(t1)
        elif i == n:
            t = float(t2)
        else:
            t = math.exp(u1 + i * h) - par.c
        peso = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        suma += peso * _omori(t, factor, par) * (t + par.c)  # dt = (t + c) du
    return suma * h / 3.0


def probabilidad(t1: float, t2: float, m: float, mm: float, par: ParametrosRJ) -> float:
    """Probabilidad de al menos una réplica de magnitud ``m`` o mayor entre ``t1`` y ``t2``: 1 - exp(-N)."""
    return -math.expm1(-numero_esperado(t1, t2, m, mm, par))


def _tiempos_simulados(
    t1: float, t2: float, m: float, mm: float, par: ParametrosRJ, rng: random.Random
) -> Iterator[float]:
    """Tiempos de una secuencia simulada de réplicas, por adelgazamiento (Lewis y Shedler 1979).

    El intervalo se parte en tramos en los que t + c se duplica como máximo. En
    cada tramo se generan candidatos de un proceso de Poisson homogéneo con la
    tasa máxima del tramo (la tasa es monótona, así que el máximo está en un
    extremo) y cada candidato se acepta con probabilidad tasa(t) / tasa máxima.
    Por la falta de memoria del proceso, cada tramo arranca en su inicio. Los
    tiempos salen en orden, de modo que basta pedir el primero para saber si la
    secuencia tiene al menos una réplica.
    """
    factor = _factor_magnitud(m, mm, par)
    inicio = float(t1)
    fin_total = float(t2)
    while inicio < fin_total:
        fin = min(fin_total, 2.0 * inicio + par.c)  # (fin + c) = 2 (inicio + c)
        cota = max(_omori(inicio, factor, par), _omori(fin, factor, par))
        t = inicio
        while True:
            t += rng.expovariate(cota)
            if t >= fin:
                break
            if rng.random() * cota < _omori(t, factor, par):
                yield t
        inicio = fin


def simular_eventos(
    t1: float, t2: float, m: float, mm: float, par: ParametrosRJ, rng: random.Random
) -> list[float]:
    """Tiempos (días) de una secuencia simulada de réplicas de magnitud ``m`` o mayor en [t1, t2)."""
    _validar_intervalo(t1, t2)
    _factor_magnitud(m, mm, par)
    return list(_tiempos_simulados(t1, t2, m, mm, par, rng))


def simular_probabilidad(
    t1: float, t2: float, m: float, mm: float, par: ParametrosRJ, n_sim: int, semilla: int
) -> float:
    """Proporción de ``n_sim`` secuencias simuladas con al menos una réplica de magnitud ``m`` o mayor.

    Monte Carlo de un proceso de Poisson no homogéneo por adelgazamiento, con
    un generador ``random.Random(semilla)`` (resultado reproducible). No usa la
    integral cerrada, así que sirve para verificar ``probabilidad``: la
    diferencia esperada es del orden del error estándar binomial
    sqrt(P (1 - P) / n_sim). El costo crece con el número esperado de réplicas.
    """
    _validar_intervalo(t1, t2)
    _factor_magnitud(m, mm, par)
    if not _es_entero(n_sim) or n_sim < 1:
        raise ValueError(f"n_sim debe ser un entero positivo; recibido {n_sim!r}")
    rng = random.Random(semilla)
    con_replica = 0
    for _ in range(int(n_sim)):
        if next(_tiempos_simulados(t1, t2, m, mm, par, rng), None) is not None:
            con_replica += 1
    return con_replica / n_sim


# ---------------------------------------------------------------------------
# Fechas y códigos
# ---------------------------------------------------------------------------


def _a_fecha(valor: str | date, campo: str = "fecha") -> date:
    """Fecha de calendario de un texto ISO 8601 (AAAA-MM-DD, con o sin hora)."""
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    texto = str(valor).strip()
    try:
        if len(texto) <= 10:
            return date.fromisoformat(texto)
        return datetime.fromisoformat(texto.replace("Z", "+00:00")).date()
    except ValueError:
        raise ValueError(f"{campo} = {valor!r} no es una fecha ISO 8601 válida (AAAA-MM-DD)") from None


def normalizar_divipola(codigo: str | int | None) -> str | None:
    """Código DIVIPOLA de municipio con cinco dígitos.

    Acepta enteros o textos sin el cero inicial (5001 -> "05001") y el código
    de ocho dígitos de un centro poblado, del que toma el municipio
    ("27001000" -> "27001").
    """
    if codigo is None:
        return None
    texto = str(codigo).strip()
    if not texto:
        return None
    if texto.isdigit():
        if len(texto) < 5:
            texto = texto.zfill(5)
        elif len(texto) == 8:
            texto = texto[:5]
    return texto


# ---------------------------------------------------------------------------
# Zonas de réplicas
# ---------------------------------------------------------------------------


@dataclass
class Zona:
    """Zona de réplicas con los campos de ``zonas_replicas.csv``.

    En modo ``rj`` el nivel se calcula con a, b, p, c, ``m_referencia``,
    ``ventana_dias`` y los umbrales; en modo ``manual`` se usa ``nivel_manual``.
    ``municipios_divipola`` admite también el texto de la tabla ("27001;27361").
    """

    zona_id: str
    nombre: str
    municipios_divipola: tuple[str, ...]
    evento_id: str
    magnitud_principal: float
    fecha_principal: str
    a: float | None
    b: float | None
    p: float | None
    c: float | None
    m_referencia: float | None
    ventana_dias: float
    modo: str
    nivel_manual: str | None
    umbral_alto: float | None
    umbral_medio: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.zona_id, str) or not self.zona_id.strip():
            raise ErrorTablas("Zona de réplicas sin zona_id")
        municipios = self.municipios_divipola
        if isinstance(municipios, str):
            municipios = municipios.split(";")
        self.municipios_divipola = tuple(str(mun).strip() for mun in municipios if str(mun).strip())
        self._validar()
        self.fecha_principal = _a_fecha(self.fecha_principal, "fecha_principal").isoformat()

    def _error(self, mensaje: str) -> ErrorTablas:
        return ErrorTablas(f"Zona {self.zona_id!r}: {mensaje}")

    def _validar(self) -> None:
        for mun in self.municipios_divipola:
            if not (len(mun) == 5 and mun.isdigit()):
                raise self._error(f"código DIVIPOLA de municipio inválido {mun!r} (cinco dígitos)")
        if len(set(self.municipios_divipola)) != len(self.municipios_divipola):
            raise self._error("hay municipios repetidos en municipios_divipola")
        if not isinstance(self.evento_id, str) or not self.evento_id.strip():
            raise self._error("falta evento_id")
        if not _es_numero(self.magnitud_principal):
            raise self._error(f"magnitud_principal inválida: {self.magnitud_principal!r}")
        try:
            _a_fecha(self.fecha_principal, "fecha_principal")
        except ValueError as exc:
            raise self._error(str(exc)) from None
        if not _es_numero(self.ventana_dias) or self.ventana_dias <= 0.0:
            raise self._error(f"ventana_dias debe ser un número positivo; recibido {self.ventana_dias!r}")
        if self.modo not in MODOS_ZONA:
            raise self._error(f"modo desconocido {self.modo!r} (use 'rj' o 'manual')")
        for nombre in ("umbral_alto", "umbral_medio"):
            valor = getattr(self, nombre)
            if valor is not None and not _es_numero(valor):
                raise self._error(f"{nombre} inválido: {valor!r}")
        if self.umbral_alto is not None and self.umbral_medio is not None:
            if not 0.0 < self.umbral_medio < self.umbral_alto <= 1.0:
                raise self._error("los umbrales deben cumplir 0 < umbral_medio < umbral_alto <= 1")
        if self.modo == "manual":
            if self.nivel_manual not in NIVELES_REPLICAS:
                raise self._error(
                    f"en modo manual nivel_manual debe ser uno de {', '.join(NIVELES_REPLICAS)}; "
                    f"recibido {self.nivel_manual!r}"
                )
            return
        if self.nivel_manual is not None:
            raise self._error("nivel_manual solo se usa en modo manual")
        requeridos = ("a", "b", "p", "c", "m_referencia", "umbral_alto", "umbral_medio")
        faltan = [n for n in requeridos if getattr(self, n) is None]
        if faltan:
            raise self._error(f"en modo rj faltan {', '.join(faltan)}")
        if not _es_numero(self.m_referencia):
            raise self._error(f"m_referencia inválida: {self.m_referencia!r}")
        try:
            ParametrosRJ(a=self.a, b=self.b, p=self.p, c=self.c)
        except ValueError as exc:
            raise self._error(str(exc)) from None

    @property
    def parametros_rj(self) -> ParametrosRJ | None:
        """Parámetros de Reasenberg y Jones de la zona (``None`` en modo manual)."""
        if self.modo != "rj":
            return None
        return ParametrosRJ(a=self.a, b=self.b, p=self.p, c=self.c)

    def a_dict(self) -> dict[str, Any]:
        return {campo: (list(v) if isinstance(v, tuple) else v) for campo, v in self.__dict__.items()}


def _texto(fila: Mapping[str, str | None], campo: str) -> str:
    return (fila.get(campo) or "").strip()


def _real(fila: Mapping[str, str | None], campo: str) -> float | None:
    texto = _texto(fila, campo)
    if not texto:
        return None
    try:
        return float(texto)
    except ValueError:
        raise ErrorTablas(f"{campo} = {texto!r} no es un número") from None


def _zona_desde_fila(fila: Mapping[str, str | None]) -> Zona:
    magnitud = _real(fila, "magnitud_principal")
    ventana = _real(fila, "ventana_dias")
    for campo, valor in (("magnitud_principal", magnitud), ("ventana_dias", ventana)):
        if valor is None:
            raise ErrorTablas(f"falta {campo}")
    return Zona(
        zona_id=_texto(fila, "zona_id"),
        nombre=_texto(fila, "nombre"),
        municipios_divipola=_texto(fila, "municipios_divipola"),
        evento_id=_texto(fila, "evento_id"),
        magnitud_principal=magnitud,
        fecha_principal=_texto(fila, "fecha_principal"),
        a=_real(fila, "a"),
        b=_real(fila, "b"),
        p=_real(fila, "p"),
        c=_real(fila, "c"),
        m_referencia=_real(fila, "m_referencia"),
        ventana_dias=ventana,
        modo=_texto(fila, "modo").lower(),
        nivel_manual=_texto(fila, "nivel_manual").lower() or None,
        umbral_alto=_real(fila, "umbral_alto"),
        umbral_medio=_real(fila, "umbral_medio"),
    )


def cargar_zonas(ruta: Path | None = None) -> dict[str, Zona]:
    """Lee y valida las zonas de réplicas (por defecto ``care/tablas/v0-lab/zonas_replicas.csv``).

    ``ruta`` puede ser el archivo o el directorio de una versión de tablas.
    Devuelve las zonas por ``zona_id`` en el orden del archivo. Un municipio no
    puede pertenecer a dos zonas. Los errores de esquema levantan ``ErrorTablas``.
    """
    archivo = RUTA_ZONAS_POR_DEFECTO if ruta is None else Path(ruta)
    if archivo.is_dir():
        archivo = archivo / NOMBRE_TABLA_ZONAS
    if not archivo.is_file():
        raise ErrorTablas(f"No existe la tabla de zonas de réplicas {archivo}")
    zonas: dict[str, Zona] = {}
    zona_de: dict[str, str] = {}
    with archivo.open(encoding="utf-8-sig", newline="") as fh:
        lector = csv.DictReader(fh)
        faltan = [c for c in COLUMNAS_ZONAS if c not in (lector.fieldnames or [])]
        if faltan:
            raise ErrorTablas(f"{archivo.name}: faltan las columnas {', '.join(faltan)}")
        for fila in lector:
            try:
                zona = _zona_desde_fila(fila)
            except ErrorTablas as exc:
                raise ErrorTablas(f"{archivo.name}, línea {lector.line_num}: {exc}") from None
            if zona.zona_id in zonas:
                raise ErrorTablas(f"{archivo.name}: la zona {zona.zona_id!r} está repetida")
            for mun in zona.municipios_divipola:
                if mun in zona_de:
                    raise ErrorTablas(
                        f"{archivo.name}: el municipio {mun} está en las zonas {zona_de[mun]!r} y {zona.zona_id!r}"
                    )
                zona_de[mun] = zona.zona_id
            zonas[zona.zona_id] = zona
    if not zonas:
        raise ErrorTablas(f"{archivo.name}: la tabla no tiene zonas")
    return zonas


def _valores(zonas: Mapping[str, Zona] | Iterable[Zona]) -> Iterable[Zona]:
    return zonas.values() if isinstance(zonas, Mapping) else zonas


def dias_desde_sismo(zona: Zona, fecha: str) -> float:
    """Días completos entre el sismo principal de la zona y ``fecha`` (error si la fecha es anterior)."""
    dia = _a_fecha(fecha)
    principal = _a_fecha(zona.fecha_principal, "fecha_principal")
    dias = (dia - principal).days
    if dias < 0:
        raise ValueError(
            f"La fecha {dia.isoformat()} es anterior al sismo principal {zona.evento_id} del "
            f"{principal.isoformat()} (zona {zona.zona_id}): no hay réplicas que evaluar antes del sismo; "
            f"revise la fecha de la inspección o el evento asignado"
        )
    return float(dias)


def clasificar_nivel(prob: float, umbral_alto: float, umbral_medio: float) -> str:
    """Nivel por probabilidad: alto si prob >= umbral_alto, medio si prob >= umbral_medio, bajo si no."""
    if not _es_numero(prob) or not 0.0 <= prob <= 1.0:
        raise ValueError(f"La probabilidad debe estar entre 0 y 1; recibido {prob!r}")
    if prob >= umbral_alto:
        return "alto"
    if prob >= umbral_medio:
        return "medio"
    return "bajo"


def _decimal(x: float, decimales: int) -> str:
    texto = f"{x:.{decimales}f}"
    if "." in texto:
        texto = texto.rstrip("0").rstrip(".")
    return texto.replace(".", ",")


def _porcentaje(x: float) -> str:
    return f"{_decimal(100.0 * x, 1)} %"


def _dias(x: float) -> str:
    return f"{_decimal(x, 2)} {'día' if x == 1 else 'días'}"


def nivel_zona(zona: Zona, fecha: str) -> tuple[str, dict]:
    """Nivel de réplicas de la zona para una inspección en ``fecha`` y su detalle.

    El detalle (serializable a JSON) trae la zona, el evento, t1 y t2 en días,
    los parámetros, el número esperado, la probabilidad, los umbrales, la
    vigencia (la ventana del cálculo: de ``fecha`` a ``fecha`` + ``ventana_dias``;
    como el nivel decae, usarlo dentro de ella queda del lado seguro), la fuente
    y una explicación en lenguaje claro. Una fecha anterior al sismo principal
    levanta ``ValueError``.
    """
    zona._validar()  # la zona es mutable: se revisa de nuevo antes de usarla
    t1 = dias_desde_sismo(zona, fecha)
    t2 = t1 + zona.ventana_dias
    dia = _a_fecha(fecha)
    detalle: dict[str, Any] = {
        "zona_id": zona.zona_id,
        "nombre": zona.nombre,
        "municipios_divipola": list(zona.municipios_divipola),
        "evento_id": zona.evento_id,
        "modo": zona.modo,
        "nivel": None,
        "fecha": dia.isoformat(),
        "fecha_principal": zona.fecha_principal,
        "magnitud_principal": zona.magnitud_principal,
        "m_referencia": zona.m_referencia,
        "t1_dias": t1,
        "t2_dias": t2,
        "ventana_dias": zona.ventana_dias,
        "vigencia_desde": dia.isoformat(),
        "vigencia_hasta": (dia + timedelta(days=zona.ventana_dias)).isoformat(),
        "parametros": {},
        "numero_esperado": None,
        "probabilidad": None,
        "umbral_alto": zona.umbral_alto,
        "umbral_medio": zona.umbral_medio,
        "fuente": "",
        "nota": NOTA_LABORATORIO,
        "explicacion": "",
    }
    if zona.modo == "manual":
        nivel = str(zona.nivel_manual)
        detalle["nivel"] = nivel
        detalle["fuente"] = f"Nivel fijado por el equipo en {NOMBRE_TABLA_ZONAS} (modo manual)"
        detalle["explicacion"] = (
            f"Zona {zona.zona_id}, {zona.nombre}: nivel {nivel} fijado por el equipo (modo manual); "
            f"no se calcula con Reasenberg y Jones."
        )
        return nivel, detalle
    par = ParametrosRJ(a=zona.a, b=zona.b, p=zona.p, c=zona.c)
    m_ref, umbral_alto, umbral_medio = float(zona.m_referencia), float(zona.umbral_alto), float(zona.umbral_medio)
    n_esperado = numero_esperado(t1, t2, m_ref, zona.magnitud_principal, par)
    prob = -math.expm1(-n_esperado)
    nivel = clasificar_nivel(prob, umbral_alto, umbral_medio)
    detalle.update(
        nivel=nivel,
        parametros=par.a_dict(),
        numero_esperado=n_esperado,
        probabilidad=prob,
        fuente=REFERENCIA_RJ,
        explicacion=(
            f"Zona {zona.zona_id}, {zona.nombre}: {_dias(t1)} después del sismo principal {zona.evento_id} "
            f"(magnitud {_decimal(zona.magnitud_principal, 2)}, {zona.fecha_principal}), la probabilidad de al "
            f"menos una réplica de magnitud {_decimal(zona.m_referencia, 2)} o mayor en los {_dias(zona.ventana_dias)} "
            f"siguientes es {_porcentaje(prob)} (número esperado {_decimal(n_esperado, 3)}; parámetros genéricos "
            f"de Reasenberg y Jones (1989): a = {_decimal(par.a, 3)}, b = {_decimal(par.b, 3)}, "
            f"p = {_decimal(par.p, 3)}, c = {_decimal(par.c, 3)} días). Nivel {nivel}: alto desde "
            f"{_porcentaje(zona.umbral_alto)} y medio desde {_porcentaje(zona.umbral_medio)}."
        ),
    )
    return nivel, detalle


def niveles_en_fecha(zonas: Mapping[str, Zona] | Iterable[Zona], fecha: str) -> dict[str, str]:
    """Nivel de réplicas de cada zona en ``fecha``: {zona_id: "alto" | "medio" | "bajo"}."""
    return {zona.zona_id: nivel_zona(zona, fecha)[0] for zona in _valores(zonas)}


def zona_de_municipio(zonas: Mapping[str, Zona] | Iterable[Zona], divipola: str | int | None) -> str | None:
    """Zona de réplicas a la que pertenece el municipio (código DIVIPOLA) o ``None`` si no tiene."""
    codigo = normalizar_divipola(divipola)
    if codigo is None:
        return None
    for zona in _valores(zonas):
        if codigo in zona.municipios_divipola:
            return zona.zona_id
    return None


__all__ = [
    "COLUMNAS_ZONAS",
    "MODOS_ZONA",
    "NOMBRE_TABLA_ZONAS",
    "NOTA_LABORATORIO",
    "PARAMETROS_GENERICOS",
    "REFERENCIA_RJ",
    "RUTA_ZONAS_POR_DEFECTO",
    "ParametrosRJ",
    "Zona",
    "cargar_zonas",
    "clasificar_nivel",
    "dias_desde_sismo",
    "nivel_zona",
    "niveles_en_fecha",
    "normalizar_divipola",
    "numero_esperado",
    "numero_esperado_numerico",
    "probabilidad",
    "simular_eventos",
    "simular_probabilidad",
    "tasa",
    "zona_de_municipio",
]
