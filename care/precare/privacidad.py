# SPDX-License-Identifier: GPL-3.0-or-later
"""Depuración de datos personales en los textos libres (prototipo de laboratorio pre-CaRe).

La usan la plataforma, antes de guardar un texto libre, y los documentos (ficha,
informe para los ocupantes y aviso provisional), antes de escribirlo: el
documento técnico pide que el informe no incluya datos personales, y el
formulario indica que no se escriban. Es una salvaguarda básica, no un
reconocedor de nombres propios.
"""

from __future__ import annotations

import re

MARCA_DATO_PERSONAL = "[dato personal omitido]"

_RE_CORREO = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_RE_TELEFONO = re.compile(r"(?<![\w+])(?:\+?57[\s.-]?)?(?:3\d{2}|60\d)[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_RE_DOCUMENTO = re.compile(
    r"\b(?:c\.\s?c\.?|cc|c[eé]dula(?:\s+de\s+ciudadan[ií]a)?|t\.\s?i\.?|nit|pasaporte|documento\s+de\s+identidad)"
    r"\s*(?:n(?:o|ro|[uú]mero)?\.?|[°º#])?\s*:?\s*\d[\d.\s-]{4,}\d",
    re.IGNORECASE,
)
_RE_NUMERO_CEDULA = re.compile(r"(?<![\w.,])\d{1,3}(?:\.\d{3}){2,3}(?!\w|[.,]\d)")
_RE_PERSONA = re.compile(
    r"\b((?i:propietari[oa]s?|ocupantes?|residentes?|habitantes?|arrendatari[oa]s?|inquilin[oa]s?|due[ñn][oa]s?|contacto))"
    r"(\s*:\s*)(?=[A-ZÁÉÍÓÚÑ])[^.;,\n]+"
)


def depurar_texto(texto: str | None) -> str:
    """Reemplaza en un texto libre los datos personales reconocibles por ``MARCA_DATO_PERSONAL``.

    Reconoce correos electrónicos; teléfonos colombianos de diez dígitos
    (móviles 3XX y fijos 60X, con o sin +57); números de documento precedidos de
    CC, cédula, TI, NIT, pasaporte o documento de identidad, y números con
    formato de cédula (1.234.567.890); y el texto que sigue a «Propietario:»,
    «Ocupante:», «Residente:», «Arrendatario:», «Inquilino:», «Dueño:» o
    «Contacto:» cuando empieza con mayúscula (un nombre). No reconoce cualquier
    nombre propio: el formulario indica que no se escriban datos personales.
    """
    if not texto:
        return ""
    t = str(texto)
    for patron in (_RE_CORREO, _RE_TELEFONO, _RE_DOCUMENTO, _RE_NUMERO_CEDULA):
        t = patron.sub(MARCA_DATO_PERSONAL, t)
    return _RE_PERSONA.sub(lambda m: m.group(1) + m.group(2) + MARCA_DATO_PERSONAL, t)


__all__ = ["MARCA_DATO_PERSONAL", "depurar_texto"]
