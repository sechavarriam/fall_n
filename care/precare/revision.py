# SPDX-License-Identifier: GPL-3.0-or-later
"""Revisión de segundo nivel de la ficha (control de calidad 4 del DT v1.3).

Toda ficha C o D y toda ficha con alertas de advertencia o bloqueantes pasa por
un revisor en un plazo máximo de 24 h (``parametros.json``); prevalece la
categoría más restrictiva entre el evaluador y el revisor. El revisor es un
ingeniero con matrícula profesional y deja un concepto escrito, que es la
justificación registrada de cada alerta (DT: «cada alerta se resuelve o se
justifica antes de la firma»); si quien hizo la inspección no es ingeniero con
matrícula (alerta ``ingeniero_sin_matricula``), la ficha emitida la firma el
revisor.

Convención de laboratorio, pendiente de decisión del equipo: las alertas
informativas (``q_por_defecto``, ``tipologia_sin_tabla_propia``) no obligan a la
revisión porque describen la procedencia de los datos, no una incoherencia; el
brief y el DT dicen «toda ficha con alertas» y ``parametros.json`` tiene
``"con_alertas": true``. La ficha deja escrita esa justificación.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime, timedelta

from .modelo import CATEGORIAS, NOMBRE_CATEGORIA, PRIORIDADES, Edificacion, Evaluador, Resultado, mas_restrictiva
from .tablas import TablasCalibracion

ROLES_REVISOR: tuple[str, ...] = ("revisor", "ingeniero")
"""Roles que pueden firmar la revisión de segundo nivel (siempre con matrícula)."""

CAUSA_REVISION = "revision_segundo_nivel"
"""Causa de la ficha emitida cuando la categoría final la fija el concepto del revisor."""

_SOLO_FECHA = re.compile(r"\d{4}-\d{2}-\d{2}")

JUSTIFICACION_INFORMATIVA = (
    "Informativa: describe la procedencia de los datos y queda registrada; en v0-lab no lleva la ficha a revisión "
    "de segundo nivel (convención de laboratorio pendiente de decisión del equipo)."
)
"""Texto con el que la ficha justifica una alerta informativa."""


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def motivos_revision(resultado: Resultado, tablas: TablasCalibracion) -> list[str]:
    """Motivos por los que la ficha requiere revisión de segundo nivel (vacío si no la requiere)."""
    cfg = tablas.parametros.get("revision_segundo_nivel", {})
    motivos: list[str] = []
    if resultado.categoria in cfg.get("categorias", []):
        motivos.append(f"categoría {resultado.categoria}")
    if cfg.get("con_alertas", False):
        n = sum(1 for a in resultado.alertas if a.severidad != "informativa")
        if n:
            motivos.append(_plural(n, "alerta de advertencia o bloqueante", "alertas de advertencia o bloqueantes"))
    return motivos


def requiere_revision(resultado: Resultado, tablas: TablasCalibracion) -> bool:
    """La ficha es C o D, o tiene alertas que no son solo informativas."""
    return bool(motivos_revision(resultado, tablas))


def _leer_instante(texto: str, que: str) -> datetime:
    try:
        return datetime.fromisoformat(str(texto).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{que} no es una fecha ISO 8601 válida: {texto!r}") from exc


def solo_fecha(texto: str) -> bool:
    """La fecha es un día (AAAA-MM-DD) sin hora."""
    return _SOLO_FECHA.fullmatch(str(texto).strip()) is not None


def transcurrido(desde: str, hasta: str) -> timedelta:
    """Tiempo entre dos instantes ISO 8601.

    Si solo uno de los dos tiene zona horaria, el otro se interpreta en esa misma
    zona. Una fecha sin hora es la medianoche de ese día.
    """
    t0 = _leer_instante(desde, "La fecha del cálculo")
    t1 = _leer_instante(hasta, "La fecha de la revisión")
    if t0.tzinfo is None and t1.tzinfo is not None:
        t0 = t0.replace(tzinfo=t1.tzinfo)
    elif t1.tzinfo is None and t0.tzinfo is not None:
        t1 = t1.replace(tzinfo=t0.tzinfo)
    return t1 - t0


def plazo_de_la_revision(calculado_en: str, fecha: str, plazo_horas: float) -> tuple[timedelta, bool]:
    """(tiempo desde el cálculo, dentro del plazo) con la misma regla que la plataforma.

    Una fecha sin hora (AAAA-MM-DD) no es anterior al cálculo si es el mismo día
    o uno posterior, y el plazo se cuenta hasta el final de ese día (lado
    seguro: sin la hora no se puede afirmar que se hizo antes). Lanza
    ``ValueError`` si la revisión es anterior al cálculo.
    """
    calculo = _leer_instante(calculado_en, "La fecha del cálculo")
    if solo_fecha(fecha):
        dia = datetime.fromisoformat(str(fecha).strip()).date()
        if dia < calculo.date():
            raise ValueError(f"La fecha de la revisión ({fecha}) es anterior al cálculo de la ficha ({calculado_en})")
        fin_del_dia = f"{dia.isoformat()}T23:59:59"
        delta = transcurrido(calculado_en, fin_del_dia)
    else:
        delta = transcurrido(calculado_en, fecha)
        if delta < timedelta(0):
            raise ValueError(f"La fecha de la revisión ({fecha}) es anterior al cálculo de la ficha ({calculado_en})")
    return delta, delta <= timedelta(hours=plazo_horas)


def _validar_revisor(revisor: Evaluador) -> None:
    rol = (revisor.rol or "").strip().lower()
    matricula = (revisor.matricula or "").strip()
    if rol not in ROLES_REVISOR:
        raise ValueError(
            "El revisor de segundo nivel debe tener rol «revisor» o «ingeniero»; "
            f"{revisor.id!r} tiene rol {revisor.rol!r}"
        )
    if not matricula:
        raise ValueError(f"El revisor de segundo nivel {revisor.id!r} no tiene matrícula profesional")


def _prioridad_revisada(
    resultado: Resultado, final: str, tablas: TablasCalibracion, edificacion: Edificacion | None = None
) -> str:
    """Prioridad para la categoría final; nunca baja la prioridad del evaluador.

    Con la edificación, la prioridad sale de la tabla con su uso real (como en
    ``decision.prioridad`` y en la plataforma). Sin ella, el uso (esencial o no)
    se deduce del par (categoría, prioridad) del evaluador; si es ambiguo (A o D
    tienen la misma prioridad en los dos casos) se toma la prioridad más alta
    posible.
    """
    if final == resultado.categoria:
        return resultado.prioridad
    tabla = tablas.parametros["prioridad"]
    if edificacion is not None:
        propuesta = tabla[final]["esencial" if edificacion.esencial else "otro"]
        return max(propuesta, resultado.prioridad, key=lambda p: PRIORIDADES.index(p) if p in PRIORIDADES else -1)
    fila = tabla.get(resultado.categoria, {})
    claves = [k for k in ("esencial", "otro") if fila.get(k) == resultado.prioridad] or ["esencial", "otro"]
    opciones = [tabla[final][k] for k in claves] + [resultado.prioridad]
    return max(opciones, key=lambda p: PRIORIDADES.index(p) if p in PRIORIDADES else -1)


def resolucion_de_alerta(codigo: str, severidad: str, final: str, revisor: Evaluador) -> str:
    """Cómo queda resuelta o justificada una alerta de la ficha con la revisión de segundo nivel."""
    if codigo == "ingeniero_sin_matricula":
        return (
            f"Resuelta: firma la ficha {revisor.nombre}, revisor(a) de segundo nivel con matrícula profesional "
            f"{(revisor.matricula or '').strip()}."
        )
    if codigo == "clase_incompatible_categoria" and final in ("C", "D"):
        return f"Resuelta: la categoría final es {final} ({NOMBRE_CATEGORIA[final]})."
    if severidad == "informativa":
        return JUSTIFICACION_INFORMATIVA
    return "Justificada en el concepto escrito del (de la) revisor(a) de segundo nivel."


def aplicar_concepto(
    resultado: Resultado,
    revisor: Evaluador,
    categoria_revisor: str,
    concepto: str,
    fecha: str,
    tablas: TablasCalibracion,
    *,
    edificacion: Edificacion | None = None,
) -> tuple[Resultado, dict]:
    """Aplica el concepto del revisor de segundo nivel y devuelve (copia de la ficha, registro).

    La copia queda con la categoría más restrictiva entre el evaluador y el
    revisor, la prioridad que corresponde a esa categoría, estado "emitida" y
    sin aviso provisional (la revisión ya no está pendiente). Si el revisor sube
    la categoría, la causa pasa a ``CAUSA_REVISION`` y la medida inmediata se
    borra: con la categoría del revisor ya no basta para volver a ocupar (las
    medidas no estructurales siguen en la explicación y en los documentos).

    El registro tiene ``revisor_id``, ``fecha``, ``categoria_evaluador``,
    ``categoria_revisor``, ``categoria_final``, ``discrepancia``,
    ``dentro_de_plazo`` (24 h o menos desde ``calculado_en``; una fecha sin hora
    cuenta hasta el final de ese día, como en la plataforma) y ``concepto``, y
    además los datos del revisor (``revisor_nombre``, ``revisor_rol``,
    ``revisor_matricula``, ``revisor_entidad``), ``causa_final``,
    ``firma_revisor`` (la firma de la ficha pasa al revisor porque quien hizo la
    inspección no es ingeniero con matrícula) y ``alertas``: la resolución o
    justificación de cada alerta de la ficha.

    ``edificacion`` (opcional) da el uso real para la prioridad; sin ella el uso
    se deduce de la ficha (ver ``_prioridad_revisada``) y, desde A, se toma la
    prioridad más alta posible. Lanza ``ValueError`` si el revisor no tiene rol
    "revisor" o "ingeniero" con matrícula, si la categoría o la fecha son
    inválidas, si la fecha es anterior al cálculo, si el concepto está vacío o si
    la edificación no es la de la ficha.
    """
    _validar_revisor(revisor)
    if edificacion is not None and edificacion.id != resultado.edificacion_id:
        raise ValueError(f"La edificación {edificacion.id!r} no es la de la ficha ({resultado.edificacion_id!r})")
    cat_revisor = (categoria_revisor or "").strip().upper()
    if cat_revisor not in CATEGORIAS:
        raise ValueError(f"Categoría del revisor inválida: {categoria_revisor!r} (se espera A, B, C o D)")
    texto = (concepto or "").strip()
    if not texto:
        raise ValueError("El concepto del revisor no puede estar vacío: justifica la categoría y las alertas")
    plazo_horas = float(tablas.parametros.get("revision_segundo_nivel", {}).get("plazo_horas", 24))
    _, dentro = plazo_de_la_revision(resultado.calculado_en, fecha, plazo_horas)

    cat_evaluador = resultado.categoria
    final = mas_restrictiva(cat_evaluador, cat_revisor)
    firma_revisor = any(a.codigo == "ingeniero_sin_matricula" for a in resultado.alertas)
    nuevo = copy.deepcopy(resultado)
    nuevo.categoria = final
    nuevo.prioridad = _prioridad_revisada(resultado, final, tablas, edificacion)
    nuevo.estado = "emitida"
    nuevo.aviso_provisional = False
    if final != cat_evaluador:
        nuevo.causa = CAUSA_REVISION
        nuevo.medida_inmediata = ""
    matricula = (revisor.matricula or "").strip()
    paso = (
        f"Revisión de segundo nivel ({fecha}) de {revisor.nombre} (matrícula {matricula}): categoría del evaluador "
        f"{cat_evaluador}, del revisor {cat_revisor}; prevalece la más restrictiva, {final} ({NOMBRE_CATEGORIA[final]})."
    )
    if final != cat_evaluador:
        paso += " La categoría final la fija el concepto del revisor."
        if resultado.causa == "no_estructural":
            paso += (
                " La medida inmediata registrada ya no basta por sí sola para volver a ocupar la edificación: lo que "
                "los pasos del cálculo dicen sobre la vuelta tras la medida queda sin efecto."
            )
    n_alertas = len(resultado.alertas)
    if n_alertas:
        paso += f" {_plural(n_alertas, 'alerta queda resuelta o justificada', 'alertas quedan resueltas o justificadas')} en la revisión."
    if firma_revisor:
        paso += " Firma la ficha el (la) revisor(a), porque quien hizo la inspección no es ingeniero con matrícula."
    if not dentro:
        paso += f" La revisión se hizo fuera del plazo de {plazo_horas:g} h."
    nuevo.explicacion = list(resultado.explicacion) + [paso]

    registro = {
        "revisor_id": revisor.id,
        "fecha": fecha,
        "categoria_evaluador": cat_evaluador,
        "categoria_revisor": cat_revisor,
        "categoria_final": final,
        "discrepancia": cat_revisor != cat_evaluador,
        "dentro_de_plazo": dentro,
        "concepto": texto,
        "revisor_nombre": revisor.nombre,
        "revisor_rol": (revisor.rol or "").strip().lower(),
        "revisor_matricula": matricula,
        "revisor_entidad": revisor.entidad or "",
        "causa_final": nuevo.causa,
        "firma_revisor": firma_revisor,
        "alertas": [
            {"codigo": a.codigo, "severidad": a.severidad, "resolucion": resolucion_de_alerta(a.codigo, a.severidad, final, revisor)}
            for a in resultado.alertas
        ],
    }
    return nuevo, registro
