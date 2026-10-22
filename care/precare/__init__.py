# SPDX-License-Identifier: GPL-3.0-or-later
"""pre-CaRe: prototipo de laboratorio que integra los componentes de la herramienta CaRe.

Integra, en un entorno controlado, el protocolo de inspección por elemento, los
factores de reducción y el índice de capacidad residual R, la regla de decisión
con réplicas, el módulo no estructural, la captura con formularios XLSForm/ODK,
la plataforma de datos, la ficha técnica, el informe para los ocupantes, el
tablero y el enlace con el motor multiescala fall_n para la calibración.

No es la herramienta de campo: es la unidad de desarrollo de laboratorio que
precede a la versión v0 del proyecto.
"""

__version__ = "0.1.0-lab"
VERSION_PROTOCOLO = "v0-lab"
AVISO_LABORATORIO = (
    "PROTOTIPO DE LABORATORIO (pre-CaRe v0-lab): resultado de una prueba en entorno "
    "controlado con tablas no calibradas para Colombia. No usar para decisiones de ocupación."
)
