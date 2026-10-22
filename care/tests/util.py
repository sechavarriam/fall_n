# SPDX-License-Identifier: GPL-3.0-or-later
"""Utilidades compartidas por las pruebas del prototipo pre-CaRe."""

from __future__ import annotations

from pathlib import Path

from precare.modelo import (
    CondicionPrevalente,
    Edificacion,
    Elemento,
    Evaluador,
    Inspeccion,
    NoEstructural,
)

RAIZ_CARE = Path(__file__).resolve().parents[1]
CASOS_LABORATORIO = RAIZ_CARE / "casos" / "laboratorio"


def edificacion(**cambios) -> Edificacion:
    base = dict(
        id="EDI-TEST-0001",
        nombre="Edificación de prueba",
        municipio_divipola="27001",
        municipio="Quibdó",
        departamento="Chocó",
        uso="vivienda",
        sistema="portico_cr",
        taxonomia_gem="CR+CIP/LFM/HBET:3",
        pisos=3,
        epoca="nsr98",
        lat=5.6822,
        lon=-76.6381,
    )
    base.update(cambios)
    return Edificacion(**base)


def evaluador(**cambios) -> Evaluador:
    base = dict(id="EV-01", nombre="Evaluador de prueba", rol="ingeniero", matricula="05202-000000", entidad="Laboratorio")
    base.update(cambios)
    return Evaluador(**base)


def elementos_uniformes(clase: str, n_por_direccion: int = 4, tipo: str = "columna_ductil", piso: int = 1) -> list[Elemento]:
    """Elementos iguales en las dos direcciones de un piso, con foto si tienen daño."""
    lista = []
    for d in ("X", "Y"):
        for i in range(n_por_direccion):
            fotos = [f"foto_{d}{i}.jpg"] if clase not in ("0", "I") else []
            lista.append(Elemento(id=f"P{piso}{d}{i}", piso=piso, direccion=d, tipo=tipo, clase=clase, fotos=fotos))
    return lista


def inspeccion(elementos=None, prevalentes=None, no_estructural=None, **cambios) -> Inspeccion:
    base = dict(
        id="INS-TEST-0001",
        edificacion=cambios.pop("edificacion", None) or edificacion(),
        evaluador=cambios.pop("evaluador", None) or evaluador(),
        evento_id="SGC-20260810",
        fecha="2026-10-21",
        zona_replicas="pacifico_centro",
        elementos=elementos if elementos is not None else elementos_uniformes("I"),
        prevalentes=prevalentes or [],
        no_estructural=no_estructural or NoEstructural(),
        fotos_generales={},
        version_formulario="2026102101",
    )
    base.update(cambios)
    return Inspeccion(**base)


__all__ = [
    "RAIZ_CARE",
    "CASOS_LABORATORIO",
    "edificacion",
    "evaluador",
    "elementos_uniformes",
    "inspeccion",
    "CondicionPrevalente",
    "Elemento",
    "NoEstructural",
]
