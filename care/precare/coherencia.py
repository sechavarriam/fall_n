# SPDX-License-Identifier: GPL-3.0-or-later
"""Controles automáticos de coherencia de la ficha (control de calidad 3 del DT v1.3).

``revisar`` compara la inspección con la ficha calculada y devuelve las alertas.
Cada alerta se resuelve o se justifica antes de la firma; las advertencias y
las bloqueantes llevan la ficha a revisión de segundo nivel (``revision``).
Este módulo no importa ``decision``: rehace por su cuenta lo que necesita (por
ejemplo, que ``colapso_parcial`` exige D), para que el control sea
independiente de la regla que revisa.

Códigos (``CODIGOS_ALERTA`` da la severidad de cada uno):

- ``foto_faltante``: elemento con clase II o más, condición que prevalece o
  riesgo de caída sin fotografía.
- ``foto_relacion_muro_columna``: pórtico con relleno o mampostería confinada (o
  sistema mixto con muros de relleno o de mampostería) sin la fotografía de la
  relación muro-columna.
- ``clase_incompatible_categoria``: elemento de clase V en el piso crítico con
  categoría final A o B.
- ``r_fuera_de_rango``: en un piso y dirección, la mitad o más de Q tiene clase
  III o más y R es 0,80 o más, o hay elementos de clase IV o V (aunque tengan
  Q = 0) y R es 0,95 o más; también, elementos con clase III o más registrados
  con Q = 0, que no entran en R.
- ``prevalente_sin_aplicar``: categoría final menos restrictiva que alguna
  condición que prevalece.
- ``tipologia_sin_tabla_propia``: tipo de elemento que usa provisionalmente los
  factores del elemento frágil de la JBDPA.
- ``tabla_eta_derivada``: tipo de elemento que usa una tabla eta alterna derivada
  en el laboratorio (por ejemplo, con el motor fall_n): no está aprobada ni es
  necesariamente conservadora, así que la ficha va a revisión.
- ``q_por_defecto``: elementos que usan el peso Q por defecto de su tipo.
- ``direccion_incompleta``: el piso crítico no tiene elementos en las dos direcciones.
- ``nudo_danado``: nudo con clase IV o V.
- ``tipo_no_corresponde_al_sistema``: tipo de elemento ajeno al sistema
  estructural (``TIPOS_POR_SISTEMA``).
- ``sistema_mixto``: el documento técnico pide confirmar en la revisión de
  segundo nivel la tipología de un sistema mixto.
- ``ingeniero_sin_matricula``: quien firma no es ingeniero o no tiene matrícula.

``zona_sin_nivel``, ``zona_distinta_del_municipio`` y ``sin_elementos`` las
genera ``decision.evaluar``.
"""

from __future__ import annotations

from .capacidad import q_elemento
from .modelo import (
    CLASES,
    DIRECCIONES,
    ORDEN_CATEGORIA,
    SISTEMAS,
    TIPOS_ELEMENTO,
    Alerta,
    Elemento,
    Inspeccion,
    Resultado,
)
from .tablas import TablasCalibracion

CODIGOS_ALERTA: dict[str, str] = {
    "foto_faltante": "advertencia",
    "foto_relacion_muro_columna": "advertencia",
    "clase_incompatible_categoria": "bloqueante",
    "r_fuera_de_rango": "advertencia",
    "prevalente_sin_aplicar": "bloqueante",
    "tipologia_sin_tabla_propia": "informativa",
    "q_por_defecto": "informativa",
    "direccion_incompleta": "advertencia",
    "nudo_danado": "advertencia",
    "tipo_no_corresponde_al_sistema": "advertencia",
    "ingeniero_sin_matricula": "bloqueante",
    "tabla_eta_derivada": "advertencia",
    "sistema_mixto": "advertencia",
    # Las tres siguientes las genera decision.evaluar:
    "zona_sin_nivel": "advertencia",
    "zona_distinta_del_municipio": "advertencia",
    "sin_elementos": "bloqueante",
}
"""Código de alerta -> severidad."""

SISTEMAS_CON_RELACION_MURO_COLUMNA: frozenset[str] = frozenset({"portico_cr_relleno", "mamposteria_confinada"})
TIPOS_CON_RELACION_MURO_COLUMNA: frozenset[str] = frozenset({"muro_relleno", "muro_mamposteria"})
"""En un sistema mixto, estos tipos exigen la fotografía de la relación muro-columna."""

_TIPOS_CONCRETO = frozenset(
    {"columna_ductil", "columna_fragil", "columna_con_aletas", "muro_sin_columnas", "muro_con_columnas", "nudo"}
)
TIPOS_POR_SISTEMA: dict[str, frozenset[str]] = {
    "portico_cr": _TIPOS_CONCRETO,
    "portico_cr_relleno": _TIPOS_CONCRETO | {"muro_relleno"},
    "muro_cr": _TIPOS_CONCRETO,
    "mamposteria_confinada": frozenset({"muro_mamposteria", "columna_ductil", "columna_fragil"}),
    "mamposteria_no_reforzada": frozenset({"muro_mamposteria"}),
    "acero": frozenset({"elemento_acero", "muro_relleno"}),
    "madera": frozenset({"panel_madera"}),
    "bahareque": frozenset({"panel_madera"}),
    "tierra": frozenset({"muro_tierra"}),
    "mixto": frozenset(TIPOS_ELEMENTO),
}
"""Tipos de elemento que corresponden a cada sistema estructural (supuesto de laboratorio)."""

_TOLERANCIA = 1e-12


def _alerta(codigo: str, mensaje: str, referencia: str = "") -> Alerta:
    return Alerta(codigo=codigo, severidad=CODIGOS_ALERTA[codigo], mensaje=mensaje, referencia=referencia)


def _indice(clase: str) -> int:
    try:
        return CLASES.index(clase)
    except ValueError as exc:
        raise ValueError(f"Clase de daño inválida: {clase!r}") from exc


def _fmt(x: float, decimales: int = 3) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def _categoria_exigida(codigo: str, categoria: str) -> str:
    """Mínimo que exige una condición que prevalece: D para colapso_parcial; si no, C o D."""
    if (codigo or "").strip() == "colapso_parcial":
        return "D"
    c = (categoria or "").strip().upper()
    return c if c in ("C", "D") else "C"


def _fotos(inspeccion: Inspeccion, tablas: TablasCalibracion) -> list[Alerta]:
    alertas: list[Alerta] = []
    clase_min = str(tablas.parametros.get("coherencia", {}).get("clase_min_foto", "II"))
    minimo = _indice(clase_min)
    for e in inspeccion.elementos:
        if _indice(e.clase) >= minimo and not e.fotos:
            alertas.append(
                _alerta(
                    "foto_faltante",
                    f"El elemento {e.id} (piso {e.piso}, dirección {e.direccion}, clase {e.clase}) no tiene "
                    f"fotografía; es obligatoria desde la clase {clase_min}.",
                    e.id,
                )
            )
    for p in inspeccion.prevalentes:
        if not p.fotos:
            alertas.append(
                _alerta("foto_faltante", f"La condición que prevalece «{p.codigo}» no tiene fotografía.", p.codigo)
            )
    ne = inspeccion.no_estructural
    if ne is not None:
        con_riesgo = [el for el in ne.elementos if el.riesgo_caida]
        if (ne.riesgo_caida or con_riesgo) and not ne.fotos and not any(el.fotos for el in con_riesgo):
            alertas.append(
                _alerta(
                    "foto_faltante", "Se registró riesgo de caída sin fotografía que lo documente.", "no_estructural"
                )
            )
    return alertas


def _foto_relacion(inspeccion: Inspeccion) -> list[Alerta]:
    sistema = inspeccion.edificacion.sistema
    if inspeccion.fotos_generales.get("relacion_muro_columna"):
        return []
    if sistema in SISTEMAS_CON_RELACION_MURO_COLUMNA:
        mensaje = (
            f"En el sistema «{SISTEMAS[sistema].lower()}» es obligatoria la fotografía de la relación "
            "muro-columna y no se registró."
        )
    elif sistema == "mixto" and any(e.tipo in TIPOS_CON_RELACION_MURO_COLUMNA for e in inspeccion.elementos):
        mensaje = (
            "En un sistema mixto con muros de relleno o de mampostería es obligatoria la fotografía de la "
            "relación muro-columna y no se registró."
        )
    else:
        return []
    return [_alerta("foto_relacion_muro_columna", mensaje, "relacion_muro_columna")]


def _clase_incompatible(inspeccion: Inspeccion, resultado: Resultado) -> list[Alerta]:
    piso = resultado.piso_critico
    if piso is None or ORDEN_CATEGORIA.get(resultado.categoria, 0) >= ORDEN_CATEGORIA["C"]:
        return []
    ids = [e.id for e in inspeccion.elementos if e.piso == piso and e.clase == "V"]
    if not ids:
        return []
    return [
        _alerta(
            "clase_incompatible_categoria",
            f"El piso crítico ({piso}) tiene elementos de clase V ({', '.join(ids)}) y la categoría final es "
            f"{resultado.categoria}: una clase V no es compatible con la ocupación normal ni con la restringida.",
            f"piso {piso}",
        )
    ]


def _r_fuera_de_rango(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> list[Alerta]:
    cfg = tablas.parametros.get("coherencia", {})
    fraccion_min = float(cfg.get("fraccion_q_clase_III_o_mas", 0.5))
    r_max = float(cfg.get("r_maximo_con_esa_fraccion", 0.80))
    r_leve = float(cfg.get("r_leve_con_clase_IV_o_V", 0.95))
    # Todos los elementos que cargan (los nudos tienen su propio control), también los de Q = 0.
    grupos: dict[tuple[int, str], list[tuple[Elemento, float]]] = {}
    for e in inspeccion.elementos:
        if tablas.peso(e.tipo) == 0.0 and e.q is None:
            continue  # tipo que no entra en R (nudo)
        grupos.setdefault((e.piso, e.direccion), []).append((e, q_elemento(e, tablas)))
    r_de = {(rp.piso, rp.direccion): rp.r for rp in resultado.r_por_piso}
    alertas: list[Alerta] = []
    for clave in sorted(grupos, key=lambda k: (k[0], DIRECCIONES.index(k[1]) if k[1] in DIRECCIONES else 9)):
        piso, direccion = clave
        grupo = grupos[clave]
        sin_q = [e.id for e, q in grupo if q == 0.0 and _indice(e.clase) >= _indice("III")]
        motivos: list[str] = []
        r = r_de.get(clave)
        if r is not None:
            q_total = sum(q for _, q in grupo)
            q_grave = sum(q for e, q in grupo if _indice(e.clase) >= _indice("III"))
            fraccion = q_grave / q_total if q_total > 0.0 else 0.0
            graves = [e.id for e, _ in grupo if e.clase in ("IV", "V")]
            if fraccion >= fraccion_min - _TOLERANCIA and r >= r_max - _TOLERANCIA:
                motivos.append(
                    f"el {fraccion * 100:.0f} % de Q tiene clase III o más y R = {_fmt(r)} es de {_fmt(r_max, 2)} o más"
                )
            if graves and r >= r_leve - _TOLERANCIA:
                motivos.append(
                    f"hay elementos de clase IV o V ({', '.join(graves)}) y R = {_fmt(r)} es de {_fmt(r_leve, 2)} o más"
                )
        if sin_q:
            motivos.append(
                f"los elementos {', '.join(sin_q)} tienen clase III o más y Q = 0, así que su daño no entra en R"
                + ("" if r is not None else " (el R de esta dirección no se calculó)")
            )
        if motivos:
            alertas.append(
                _alerta(
                    "r_fuera_de_rango",
                    f"Piso {piso}, dirección {direccion}: {'; '.join(motivos)}. R está fuera del rango "
                    "esperado para el daño registrado (revisar los pesos Q y la tabla de factores eta).",
                    f"piso {piso} {direccion}",
                )
            )
    return alertas


def _prevalentes_sin_aplicar(inspeccion: Inspeccion, resultado: Resultado) -> list[Alerta]:
    alertas: list[Alerta] = []
    final = ORDEN_CATEGORIA.get(resultado.categoria, -1)
    for p in inspeccion.prevalentes:
        exigida = _categoria_exigida(p.codigo, p.categoria)
        if final < ORDEN_CATEGORIA[exigida]:
            alertas.append(
                _alerta(
                    "prevalente_sin_aplicar",
                    f"La condición que prevalece «{p.codigo}» exige al menos la categoría {exigida} y la "
                    f"categoría final es {resultado.categoria}.",
                    p.codigo,
                )
            )
    return alertas


def usa_factores_fragiles(tipo: str, tablas: TablasCalibracion) -> bool:
    """El tipo usa exactamente los factores eta del elemento frágil de la JBDPA (fila ``columna_fragil``)."""
    return tablas.eta.get(tipo) == tablas.eta.get("columna_fragil")


def _tipos_sin_tabla(inspeccion: Inspeccion, tablas: TablasCalibracion) -> list[Alerta]:
    """Tipos sin tabla propia: con los factores frágiles (informativa) o con una tabla derivada (advertencia)."""
    tipos: dict[str, None] = {}
    for e in inspeccion.elementos:
        if q_elemento(e, tablas) > 0.0 and not tablas.tabla_propia.get(e.tipo, False):
            tipos.setdefault(e.tipo, None)
    alertas = []
    for t in tipos:
        nombre = TIPOS_ELEMENTO.get(t, t).lower()
        if usa_factores_fragiles(t, tablas):
            alertas.append(
                _alerta(
                    "tipologia_sin_tabla_propia",
                    f"El tipo «{nombre}» no tiene tabla de factores eta propia en las tablas {tablas.version}: usa "
                    "provisionalmente los factores del elemento frágil de la JBDPA (criterio conservador).",
                    t,
                )
            )
        else:
            eta = tablas.eta.get(t, {})
            valores = ", ".join(f"{c} {_fmt(eta[c], 3)}" for c in CLASES if c in eta and c != "0")
            alertas.append(
                _alerta(
                    "tabla_eta_derivada",
                    f"El tipo «{nombre}» usa una tabla eta alterna derivada en el laboratorio (tablas {tablas.version}; "
                    f"{valores}): no está aprobada ni calibrada para Colombia y no es necesariamente conservadora "
                    "frente a la JBDPA. La ficha va a revisión de segundo nivel.",
                    t,
                )
            )
    return alertas


def _q_por_defecto(inspeccion: Inspeccion, tablas: TablasCalibracion) -> list[Alerta]:
    en_r = [e for e in inspeccion.elementos if q_elemento(e, tablas) > 0.0]
    por_defecto = [e for e in en_r if e.q is None]
    if not por_defecto:
        return []
    return [
        _alerta(
            "q_por_defecto",
            f"{len(por_defecto)} de {len(en_r)} elementos que entran en R usan el peso Q por defecto de su tipo "
            "(índice de resistencia normalizado de la JBDPA).",
        )
    ]


def _direccion_incompleta(resultado: Resultado) -> list[Alerta]:
    piso = resultado.piso_critico
    if piso is None:
        return []
    presentes = {rp.direccion for rp in resultado.r_por_piso if rp.piso == piso}
    faltan = [d for d in DIRECCIONES if d not in presentes]
    if not faltan:
        return []
    return [
        _alerta(
            "direccion_incompleta",
            f"El piso crítico ({piso}) no tiene elementos que entren en R en la dirección {', '.join(faltan)}: "
            "el R de esa dirección no se calculó.",
            f"piso {piso}",
        )
    ]


def _nudos(inspeccion: Inspeccion) -> list[Alerta]:
    return [
        _alerta(
            "nudo_danado",
            f"El nudo {e.id} (piso {e.piso}, dirección {e.direccion}) tiene clase {e.clase}; el nudo no entra "
            "en R, pero su daño debe revisarlo el ingeniero.",
            e.id,
        )
        for e in inspeccion.elementos
        if e.tipo == "nudo" and _indice(e.clase) >= _indice("IV")
    ]


def _tipo_sistema(inspeccion: Inspeccion) -> list[Alerta]:
    sistema = inspeccion.edificacion.sistema
    permitidos = TIPOS_POR_SISTEMA.get(sistema)
    if permitidos is None:
        return [
            _alerta(
                "tipo_no_corresponde_al_sistema",
                f"El sistema estructural «{sistema}» no está en el vocabulario: no se puede comprobar el tipo "
                "de los elementos.",
                sistema,
            )
        ]
    ajenos: dict[str, list[str]] = {}
    for e in inspeccion.elementos:
        if e.tipo not in permitidos:
            ajenos.setdefault(e.tipo, []).append(e.id)
    return [
        _alerta(
            "tipo_no_corresponde_al_sistema",
            f"Los elementos {', '.join(ids)} son de tipo «{TIPOS_ELEMENTO.get(tipo, tipo).lower()}», que no "
            f"corresponde al sistema «{SISTEMAS[sistema].lower()}».",
            tipo,
        )
        for tipo, ids in ajenos.items()
    ]


def _mixto(inspeccion: Inspeccion) -> list[Alerta]:
    if inspeccion.edificacion.sistema != "mixto":
        return []
    return [
        _alerta(
            "sistema_mixto",
            "Sistema mixto: la tipología (qué sistema carga en cada piso y dirección) se confirma en la revisión de "
            "segundo nivel. R usa los factores de cada tipo de elemento y la regla aplica el margen de las tipologías "
            "sin fragilidad propia si algún elemento es de acero, madera, bahareque o tierra.",
            "mixto",
        )
    ]


def _firma(inspeccion: Inspeccion) -> list[Alerta]:
    ev = inspeccion.evaluador
    rol = (ev.rol or "").strip().lower()
    matricula = (ev.matricula or "").strip()
    if rol == "ingeniero" and matricula:
        return []
    faltas = []
    if rol != "ingeniero":
        faltas.append(f"quien firma tiene rol «{ev.rol}»")
    if not matricula:
        faltas.append("no registra matrícula profesional")
    return [
        _alerta(
            "ingeniero_sin_matricula",
            f"La ficha debe firmarla un ingeniero con matrícula profesional; {' y '.join(faltas)}.",
            ev.id,
        )
    ]


def revisar(inspeccion: Inspeccion, resultado: Resultado, tablas: TablasCalibracion) -> list[Alerta]:
    """Alertas de coherencia entre la inspección y la ficha calculada, en un orden fijo."""
    alertas: list[Alerta] = []
    alertas += _fotos(inspeccion, tablas)
    alertas += _foto_relacion(inspeccion)
    alertas += _clase_incompatible(inspeccion, resultado)
    alertas += _r_fuera_de_rango(inspeccion, resultado, tablas)
    alertas += _prevalentes_sin_aplicar(inspeccion, resultado)
    alertas += _tipos_sin_tabla(inspeccion, tablas)
    alertas += _q_por_defecto(inspeccion, tablas)
    alertas += _direccion_incompleta(resultado)
    alertas += _nudos(inspeccion)
    alertas += _tipo_sistema(inspeccion)
    alertas += _mixto(inspeccion)
    alertas += _firma(inspeccion)
    return alertas
