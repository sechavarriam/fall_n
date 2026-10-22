# SPDX-License-Identifier: GPL-3.0-or-later
"""Tablas versionadas de calibración y de decisión del prototipo pre-CaRe.

Cada versión vive en un directorio (por ejemplo ``care/tablas/v0-lab``) con:

- ``manifest.json``: versión, fecha, estado de aprobación y fuentes;
- ``eta.csv``: factor de reducción eta por tipo de elemento y clase de daño,
  el peso por defecto del elemento en el piso (índice de resistencia
  normalizado) y si el tipo tiene tabla propia;
- ``decision.csv``: categoría por banda de R y nivel de réplicas;
- ``parametros.json``: umbrales de las bandas y demás parámetros de la regla.

La ficha registra siempre la versión con la que se calculó (control de calidad
1 del documento técnico: tablas publicadas y versionadas).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .modelo import CATEGORIAS, CLASES, NIVELES_REPLICAS, TIPOS_ELEMENTO

BANDAS: tuple[str, ...] = ("leve", "ligero", "moderado", "severo", "colapso")

DIRECTORIO_TABLAS = Path(__file__).resolve().parents[1] / "tablas"
VERSION_POR_DEFECTO = "v0-lab"


class ErrorTablas(ValueError):
    """La tabla no cumple el esquema o sus valores son incoherentes."""


@dataclass
class TablasCalibracion:
    version: str
    estado: str
    fecha: str
    aprobacion: str
    fuentes: dict[str, str]
    eta: dict[str, dict[str, float]]
    peso_q: dict[str, float]
    tabla_propia: dict[str, bool]
    matriz_decision: dict[str, dict[str, str]]
    parametros: dict[str, Any]
    directorio: Path | None = None
    notas: list[str] = field(default_factory=list)

    # -- consultas -------------------------------------------------------
    def factor_eta(self, tipo: str, clase: str) -> float:
        try:
            return self.eta[tipo][clase]
        except KeyError as exc:
            raise ErrorTablas(f"No hay factor eta para tipo={tipo!r}, clase={clase!r}") from exc

    def peso(self, tipo: str) -> float:
        try:
            return self.peso_q[tipo]
        except KeyError as exc:
            raise ErrorTablas(f"No hay peso por defecto para el tipo {tipo!r}") from exc

    def banda(self, r: float) -> str:
        """Banda de daño de la JBDPA según R (fracción entre 0 y 1)."""
        u = self.parametros["umbrales_banda"]
        if r <= 0.0:
            return "colapso"
        if r >= u["leve"]:
            return "leve"
        if r >= u["ligero"]:
            return "ligero"
        if r >= u["moderado"]:
            return "moderado"
        return "severo"

    def categoria_por_banda(self, banda: str, nivel: str) -> str:
        try:
            return self.matriz_decision[banda][nivel]
        except KeyError as exc:
            raise ErrorTablas(f"La matriz no define banda={banda!r}, nivel={nivel!r}") from exc


def _leer_csv(ruta: Path) -> list[dict[str, str]]:
    with ruta.open(encoding="utf-8", newline="") as fh:
        return [dict(fila) for fila in csv.DictReader(fh)]


def leer_eta(ruta: Path) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, bool]]:
    """Lee una tabla de factores eta con el esquema de ``eta.csv``."""
    eta: dict[str, dict[str, float]] = {}
    peso: dict[str, float] = {}
    propia: dict[str, bool] = {}
    for fila in _leer_csv(ruta):
        tipo = fila["tipo"].strip()
        valores = {c: float(fila[f"clase_{c}"]) for c in CLASES}
        eta[tipo] = valores
        peso[tipo] = float(fila["peso_q"])
        propia[tipo] = fila["tabla_propia"].strip().lower() == "si"
    return eta, peso, propia


def validar(t: TablasCalibracion) -> None:
    """Comprueba el esquema y la coherencia física de las tablas."""
    for tipo, valores in t.eta.items():
        if tipo not in TIPOS_ELEMENTO:
            raise ErrorTablas(f"Tipo de elemento desconocido en eta.csv: {tipo!r}")
        previo = None
        for clase in CLASES:
            v = valores[clase]
            if not 0.0 <= v <= 1.0:
                raise ErrorTablas(f"eta fuera de [0, 1] para {tipo}/{clase}: {v}")
            if previo is not None and v > previo + 1e-12:
                raise ErrorTablas(f"eta crece con la clase de daño en {tipo}: {clase}")
            previo = v
        if valores["0"] != 1.0:
            raise ErrorTablas(f"Un elemento sin daño debe tener eta = 1 ({tipo})")
        if t.peso_q[tipo] < 0.0:
            raise ErrorTablas(f"Peso negativo para {tipo}")
    for banda in BANDAS:
        fila = t.matriz_decision.get(banda)
        if fila is None:
            raise ErrorTablas(f"La matriz de decisión no tiene la banda {banda!r}")
        for nivel in NIVELES_REPLICAS:
            if fila.get(nivel) not in CATEGORIAS:
                raise ErrorTablas(f"Categoría inválida en la matriz: {banda}/{nivel}")
    u = t.parametros["umbrales_banda"]
    if not 1.0 >= u["leve"] > u["ligero"] > u["moderado"] > 0.0:
        raise ErrorTablas("Los umbrales de las bandas deben decrecer: leve > ligero > moderado > 0")


def cargar_tablas(version_o_ruta: str | Path = VERSION_POR_DEFECTO, eta_alterna: Path | None = None) -> TablasCalibracion:
    """Carga y valida una versión de las tablas.

    ``version_o_ruta`` es el nombre de un subdirectorio de ``care/tablas`` o una
    ruta. ``eta_alterna`` reemplaza la tabla eta (por ejemplo, la derivada con el
    motor multiescala) y marca la versión como derivada.
    """
    directorio = Path(version_o_ruta)
    if not directorio.is_dir():
        directorio = DIRECTORIO_TABLAS / str(version_o_ruta)
    if not directorio.is_dir():
        raise ErrorTablas(f"No existe el directorio de tablas {directorio}")
    manifest = json.loads((directorio / "manifest.json").read_text(encoding="utf-8"))
    eta, peso, propia = leer_eta(directorio / "eta.csv")
    notas: list[str] = []
    version = manifest["version"]
    if eta_alterna is not None:
        eta_alt, peso_alt, propia_alt = leer_eta(Path(eta_alterna))
        eta.update(eta_alt)
        peso.update(peso_alt)
        propia.update(propia_alt)
        version = f"{version}+{Path(eta_alterna).stem}"
        notas.append(f"Tabla eta reemplazada parcialmente por {Path(eta_alterna).name}")
    matriz: dict[str, dict[str, str]] = {}
    for fila in _leer_csv(directorio / "decision.csv"):
        matriz[fila["banda"].strip()] = {n: fila[n].strip() for n in NIVELES_REPLICAS}
    parametros = json.loads((directorio / "parametros.json").read_text(encoding="utf-8"))
    tablas = TablasCalibracion(
        version=version,
        estado=manifest["estado"],
        fecha=manifest["fecha"],
        aprobacion=manifest["aprobacion"],
        fuentes=manifest.get("fuentes", {}),
        eta=eta,
        peso_q=peso,
        tabla_propia=propia,
        matriz_decision=matriz,
        parametros=parametros,
        directorio=directorio,
        notas=notas,
    )
    validar(tablas)
    return tablas
