# SPDX-License-Identifier: GPL-3.0-or-later
"""Índice de capacidad residual R por piso y dirección (JBDPA; Nakano et al. 2004).

R = capacidad remanente / capacidad original ≈ Σ ηᵢ Qᵢ / Σ Qᵢ, donde ηᵢ es el
factor de reducción del elemento i según su tipo y su clase de daño
(``eta.csv``) y Qᵢ su aporte a la resistencia del piso (índice de resistencia
normalizado de la JBDPA). Se calcula por piso y por dirección principal; la
ficha reporta el menor y el piso crítico es el que lo produce.

``r_jbdpa_ec3`` es la forma cerrada de la Ec. 3 de Nakano et al. (2004),
escrita con los coeficientes del artículo y sin leer las tablas, para verificar
``r_por_piso_direccion`` de forma independiente.

Prototipo de laboratorio (v0-lab): las tablas no están calibradas para Colombia.
"""

from __future__ import annotations

import math

from .modelo import CLASES, DIRECCIONES, Elemento, ResultadoPiso
from .tablas import TablasCalibracion

DECIMALES_R = 12
"""Decimales con los que se redondea R.

Evita que el ruido de coma flotante cambie la banda en los bordes: sin redondeo,
tres columnas dúctiles de clase I dan 0,9499999999999998 en lugar de 0,95
(banda «ligero» en lugar de «leve»)."""

TIPOS_EC3: tuple[str, ...] = (
    "columna_fragil",  # S
    "columna_ductil",  # M
    "muro_sin_columnas",  # W
    "columna_con_aletas",  # CW
    "muro_con_columnas",  # CWC
)
"""Tipos de elemento de la Ec. 3 de Nakano et al. (2004)."""


def q_elemento(e: Elemento, tablas: TablasCalibracion) -> float:
    """Peso Q del elemento: el registrado (``e.q``) o, si falta, el peso por defecto de su tipo."""
    if e.q is not None:
        return float(e.q)
    return tablas.peso(e.tipo)


def _validar_elemento(e: Elemento) -> None:
    if isinstance(e.piso, bool) or not isinstance(e.piso, int):
        raise ValueError(f"El piso del elemento {e.id!r} debe ser un entero: {e.piso!r}")
    if e.direccion not in DIRECCIONES:
        raise ValueError(f"Dirección inválida en el elemento {e.id!r}: {e.direccion!r} (se espera 'X' o 'Y')")
    if e.clase not in CLASES:
        raise ValueError(
            f"Clase de daño inválida en el elemento {e.id!r}: {e.clase!r} (se espera una de {', '.join(CLASES)})"
        )


def r_por_piso_direccion(elementos: list[Elemento], tablas: TablasCalibracion) -> list[ResultadoPiso]:
    """R = Σ η·Q / Σ Q por (piso, dirección), ordenado por piso y luego X antes que Y.

    Los elementos con Q = 0 (los nudos, por ejemplo) no entran en R ni en
    ``n_elementos``, así que los grupos con Σ Q = 0 no aparecen. Un tipo con
    peso 0 en las tablas (el nudo) no entra nunca en R: si trae un Q mayor que
    cero se rechaza, porque con η = 1 en todas sus clases aumentaría R aunque
    esté dañado. Lanza ``ValueError`` si un elemento tiene piso, dirección,
    clase o Q inválidos y ``ErrorTablas`` (subclase de ``ValueError``) si su
    tipo no está en las tablas.
    """
    grupos: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for e in elementos:
        _validar_elemento(e)
        eta = tablas.factor_eta(e.tipo, e.clase)
        q = q_elemento(e, tablas)
        if e.q is not None and q > 0.0 and tablas.peso(e.tipo) == 0.0:
            raise ValueError(
                f"El elemento {e.id!r} es de tipo {e.tipo!r}, que no entra en R (peso 0 en las tablas {tablas.version}): "
                "no admite un Q registrado"
            )
        if not math.isfinite(q) or q < 0.0:
            raise ValueError(f"Q inválido en el elemento {e.id!r}: {q!r} (debe ser finito y no negativo)")
        if q == 0.0:
            continue  # se registra, pero no entra en R
        grupos.setdefault((e.piso, e.direccion), []).append((eta * q, q))
    resultados: list[ResultadoPiso] = []
    for piso, direccion in sorted(grupos, key=lambda k: (k[0], DIRECCIONES.index(k[1]))):
        pares = grupos[(piso, direccion)]
        q_total = math.fsum(q for _, q in pares)
        r = round(math.fsum(eta_q for eta_q, _ in pares) / q_total, DECIMALES_R)
        resultados.append(ResultadoPiso(piso=piso, direccion=direccion, r=r, n_elementos=len(pares), q_total=q_total))
    return resultados


def r_critico(resultados: list[ResultadoPiso]) -> ResultadoPiso | None:
    """Grupo de menor R; en empate, el piso menor y luego X antes que Y.

    El empate se decide con R redondeado a ``DECIMALES_R`` decimales. Devuelve
    ``None`` si la lista está vacía.
    """
    if not resultados:
        return None

    def clave(rp: ResultadoPiso) -> tuple[float, int, int]:
        orden = DIRECCIONES.index(rp.direccion) if rp.direccion in DIRECCIONES else len(DIRECCIONES)
        return (round(rp.r, DECIMALES_R), rp.piso, orden)

    return min(resultados, key=clave)


def r_jbdpa_ec3(conteos: dict[str, dict[str, int]]) -> float:
    """R por la forma cerrada de la Ec. 3 de Nakano et al. (2004), como fracción.

    ``conteos[tipo][clase]`` es el número de elementos de ese tipo (``TIPOS_EC3``)
    en esa clase de daño (``CLASES``; "0" es sin daño). Los coeficientes son los
    del artículo y no se leen de las tablas:

        R = (A0 + A1 + A2 + A3 + A4 + A5) / Aorg
        A0 = S0 + M0 + W0 + 2 CW0 + 6 CWC0
        A1 = 0,95 S1 + 0,95 M1 + 0,95 W1 + 1,9 CW1 + 5,7 CWC1
        A2 = 0,6 S2 + 0,75 M2 + 0,6 W2 + 1,2 CW2 + 3,6 CWC2
        A3 = 0,3 S3 + 0,5 M3 + 0,3 W3 + 0,6 CW3 + 1,8 CWC3
        A4 = 0,1 M4
        A5 = 0
        Aorg = Ssum + Msum + Wsum + 2 CWsum + 6 CWCsum

    con S columnas frágiles, M columnas dúctiles, W muros sin columnas de borde,
    CW columnas con aletas y CWC muros con columnas de borde. Lanza
    ``ValueError`` con tipos o clases desconocidos, conteos negativos o no
    enteros, o si no hay elementos (Aorg = 0).
    """
    for tipo, por_clase in conteos.items():
        if tipo not in TIPOS_EC3:
            raise ValueError(f"Tipo no previsto en la Ec. 3: {tipo!r} (se espera uno de {', '.join(TIPOS_EC3)})")
        for clase, n in por_clase.items():
            if clase not in CLASES:
                raise ValueError(f"Clase de daño desconocida en la Ec. 3: {clase!r}")
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"El conteo de {tipo}/{clase} debe ser un entero no negativo: {n!r}")

    def conteo(tipo: str) -> dict[str, int]:
        por_clase = conteos.get(tipo, {})
        return {c: por_clase.get(c, 0) for c in CLASES}

    s = conteo("columna_fragil")
    m = conteo("columna_ductil")
    w = conteo("muro_sin_columnas")
    cw = conteo("columna_con_aletas")
    cwc = conteo("muro_con_columnas")

    a0 = s["0"] + m["0"] + w["0"] + 2 * cw["0"] + 6 * cwc["0"]
    a1 = 0.95 * s["I"] + 0.95 * m["I"] + 0.95 * w["I"] + 1.9 * cw["I"] + 5.7 * cwc["I"]
    a2 = 0.6 * s["II"] + 0.75 * m["II"] + 0.6 * w["II"] + 1.2 * cw["II"] + 3.6 * cwc["II"]
    a3 = 0.3 * s["III"] + 0.5 * m["III"] + 0.3 * w["III"] + 0.6 * cw["III"] + 1.8 * cwc["III"]
    a4 = 0.1 * m["IV"]
    a5 = 0.0
    a_org = sum(s.values()) + sum(m.values()) + sum(w.values()) + 2 * sum(cw.values()) + 6 * sum(cwc.values())
    if a_org == 0:
        raise ValueError("No hay elementos: Aorg = 0 y R no está definido")
    return round(math.fsum((a0, a1, a2, a3, a4, a5)) / a_org, DECIMALES_R)
