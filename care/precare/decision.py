# SPDX-License-Identifier: GPL-3.0-or-later
"""Regla de decisión del prototipo pre-CaRe (v0-lab).

Combina las componentes del documento técnico (DT v1.3, §14.2.2):

1. categoría por R: matriz banda x nivel de réplicas de la zona, escalamiento por
   uso esencial y margen de las tipologías sin fragilidad propia;
2. condiciones que prevalecen sobre R (fijan C o D por sí solas);
3. daño no estructural (B o C; por sí solo nunca lleva a D).

Prevalece la categoría más restrictiva. ``evaluar`` calcula la ficha completa,
corre los controles de coherencia y marca la revisión de segundo nivel. Las
tablas son de laboratorio (v0-lab) y no están calibradas para Colombia; la
decisión final la toma la autoridad competente.

Componentes de la regla con réplicas del DT (Tabla 27) y cómo las representa
v0-lab: la fragilidad de la edificación dañada entra por la banda de R (no hay
curvas de fragilidad, que calibra el proyecto); la amenaza de las réplicas, por
el nivel de la zona (alto, medio o bajo; Reasenberg y Jones o nivel manual), y la
amenaza sísmica de fondo de la NSR-10, que no desaparece cuando cesan las
réplicas, por la columna «bajo» de la matriz, que es el piso de la regla: con
réplicas bajas la categoría por R nunca baja de la de esa columna. No hay un
cálculo explícito de la amenaza de fondo ni un modelo de movimiento del terreno.

Bordes de las bandas: v0-lab asigna un R igual a un umbral a la banda superior
(R ≥ 0,95 es «leve», como fija el brief); la guía de la JBDPA usa desigualdades
estrictas y pide examinar con cuidado los casos cercanos a los límites, así que
la explicación de la ficha avisa cuando R cae justo en un umbral.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from . import VERSION_PROTOCOLO
from . import coherencia, revision
from .capacidad import DECIMALES_R, q_elemento, r_critico, r_por_piso_direccion
from .modelo import (
    CATEGORIAS,
    CONDICIONES_PREVALENTES,
    NIVELES_NO_ESTRUCTURAL,
    NIVELES_REPLICAS,
    NOMBRE_CATEGORIA,
    ORDEN_CATEGORIA,
    SISTEMAS,
    TIPOS_ELEMENTO,
    USOS,
    Alerta,
    CondicionPrevalente,
    Edificacion,
    Inspeccion,
    NoEstructural,
    Resultado,
    mas_restrictiva,
)
from .tablas import TablasCalibracion

CATEGORIA_SIN_R = "C"
"""Categoría mínima cuando no hay elementos con Q > 0 (criterio conservador)."""

ORDEN_CAUSA: tuple[str, ...] = ("prevalente", "R", "margen_tipologia", "no_estructural")
"""Desempate de la causa cuando varias componentes dan la categoría final."""

_TEXTO_CAUSA: dict[str, str] = {
    "prevalente": "una condición que prevalece sobre R",
    "R": "el índice R",
    "margen_tipologia": "el margen de las tipologías sin fragilidad propia",
    "no_estructural": "el daño no estructural",
}


# ---------------------------------------------------------------------------
# Utilidades de texto y validación
# ---------------------------------------------------------------------------


def _fmt(x: float, decimales: int = 2) -> str:
    """Número con coma decimal."""
    return f"{x:.{decimales}f}".replace(".", ",")


def _fmt_r(r: float, tablas: TablasCalibracion) -> str:
    """R con tres decimales, o con los que hagan falta para no confundirlo con un umbral que no alcanza."""
    u = tablas.parametros["umbrales_banda"]
    limites = [float(u[k]) for k in ("leve", "ligero", "moderado")]
    margen = tablas.parametros.get("margen_tipologias", {}).get("r_casi_uno")
    if margen is not None:
        limites.append(float(margen))
    texto = f"{r:.3f}"
    for decimales in range(3, DECIMALES_R + 1):
        texto = f"{r:.{decimales}f}"
        if not any(float(texto) == lim and r != lim for lim in limites):
            break
    return texto.replace(".", ",")


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _descripcion_banda(banda: str, tablas: TablasCalibracion) -> str:
    u = tablas.parametros["umbrales_banda"]
    leve, ligero, moderado = (_fmt(float(u[k])) for k in ("leve", "ligero", "moderado"))
    return {
        "leve": f"R de {leve} o más",
        "ligero": f"R desde {ligero} hasta menos de {leve}",
        "moderado": f"R desde {moderado} hasta menos de {ligero}",
        "severo": f"R mayor que 0 y menor que {moderado}",
        "colapso": "R igual a 0",
    }[banda]


_BANDAS_DE_UMBRAL: dict[str, tuple[str, str]] = {
    "leve": ("ligero", "leve"),
    "ligero": ("moderado", "ligero"),
    "moderado": ("severo", "moderado"),
}
"""Umbral -> (banda de abajo, banda de arriba)."""


def _texto_borde(r: float, r_txt: str, tablas: TablasCalibracion) -> str | None:
    """Aviso cuando R cae justo en un umbral de banda (la regla lo asigna a la banda superior)."""
    u = tablas.parametros["umbrales_banda"]
    for clave, (abajo, arriba) in _BANDAS_DE_UMBRAL.items():
        if abs(r - float(u[clave])) <= 1e-9:
            return (
                f"R = {r_txt} está justo en el borde entre las bandas «{abajo}» y «{arriba}»: la regla v0-lab lo "
                f"asigna a «{arriba}» (R igual al umbral, convención del prototipo); la guía de la JBDPA pide "
                "examinar con cuidado los casos cercanos a los límites."
            )
    return None


def tipos_sin_fragilidad_propia(tablas: TablasCalibracion) -> frozenset[str]:
    """Tipos de elemento propios de las tipologías sin fragilidad propia (acero, madera, bahareque, tierra).

    Son los tipos de esos sistemas que no aparecen en ningún otro sistema salvo el
    mixto (``coherencia.TIPOS_POR_SISTEMA``): en v0-lab, ``elemento_acero``,
    ``panel_madera`` y ``muro_tierra``. Con ellos se aplica el margen aunque el
    sistema declarado sea otro (por ejemplo, «mixto»).
    """
    sin_fragilidad = set(tablas.parametros.get("tipologias_sin_fragilidad_propia", []))
    propios = {t for s in sin_fragilidad for t in coherencia.TIPOS_POR_SISTEMA.get(s, ())}
    otros = {
        t for s, tipos in coherencia.TIPOS_POR_SISTEMA.items() if s not in sin_fragilidad and s != "mixto" for t in tipos
    }
    return frozenset(propios - otros)


def _validar_nivel(nivel: str) -> str:
    if nivel not in NIVELES_REPLICAS:
        raise ValueError(f"Nivel de réplicas inválido: {nivel!r} (se espera bajo, medio o alto)")
    return nivel


def _validar_r(r: float) -> float:
    try:
        valor = float(r)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"R debe ser un número: {r!r}") from exc
    if math.isnan(valor) or valor < 0.0 or valor > 1.0 + 1e-9:
        raise ValueError(f"R debe estar entre 0 y 1: {r!r}")
    return round(min(valor, 1.0), DECIMALES_R)


def _instante(ahora: str | None) -> str:
    if ahora is None:
        return datetime.now().astimezone().isoformat(timespec="seconds")
    texto = str(ahora).strip()
    try:
        datetime.fromisoformat(texto)
    except ValueError as exc:
        raise ValueError(f"'ahora' no es una fecha ISO 8601 válida: {ahora!r}") from exc
    return texto


# ---------------------------------------------------------------------------
# Componentes de la regla
# ---------------------------------------------------------------------------


def nivel_replicas_para(
    inspeccion: Inspeccion, niveles: dict[str, str] | None, tablas: TablasCalibracion
) -> tuple[str, list[Alerta]]:
    """Nivel de réplicas (bajo, medio o alto) de la zona de la inspección.

    ``niveles`` (zona -> nivel) lo fija el equipo para la fecha de la inspección,
    por ejemplo con ``replicas.niveles_en_fecha``; el evaluador no calcula
    probabilidades. Si la zona no tiene nivel se usa ``nivel_replicas_por_defecto``
    (alto) y se devuelve la alerta ``zona_sin_nivel``. Un nivel desconocido en
    ``niveles`` lanza ``ValueError``.
    """
    zona = (inspeccion.zona_replicas or "").strip()
    asignado = (niveles or {}).get(zona) if zona else None
    if asignado is not None and str(asignado).strip():
        nivel = str(asignado).strip().lower()
        if nivel not in NIVELES_REPLICAS:
            raise ValueError(f"Nivel de réplicas inválido para la zona {zona!r}: {asignado!r}")
        return nivel, []
    defecto = _validar_nivel(str(tablas.parametros.get("nivel_replicas_por_defecto", "alto")).strip().lower())
    if zona:
        mensaje = (
            f"La zona de réplicas «{zona}» no tiene nivel asignado para la fecha de la inspección: se usa el "
            f"nivel por defecto «{defecto}» (criterio conservador) hasta que el equipo lo fije."
        )
    else:
        mensaje = (
            f"La inspección no indica zona de réplicas: se usa el nivel por defecto «{defecto}» (criterio "
            "conservador) hasta que el equipo fije la zona y su nivel."
        )
    alerta = Alerta("zona_sin_nivel", coherencia.CODIGOS_ALERTA["zona_sin_nivel"], mensaje, referencia=zona)
    return defecto, [alerta]


@dataclass
class _DetalleR:
    banda: str
    categoria_matriz: str
    categoria_escalada: str
    """Categoría después de la matriz y del escalamiento por uso esencial."""
    categoria: str
    """Categoría por R final (con el margen de tipologías)."""
    margen_aplicado: bool
    explicacion: list[str]


def _detalle_por_r(
    r: float, nivel: str, edificacion: Edificacion, tablas: TablasCalibracion, tipos: Iterable[str] | None = None
) -> _DetalleR:
    _validar_nivel(nivel)
    r = _validar_r(r)
    p = tablas.parametros
    banda = tablas.banda(r)
    r_txt = _fmt_r(r, tablas)
    pasos = [f"Con R = {r_txt} la banda de daño es «{banda}» ({_descripcion_banda(banda, tablas)})."]
    borde = _texto_borde(r, r_txt, tablas)
    if borde:
        pasos.append(borde)

    cat = tablas.categoria_por_banda(banda, nivel)
    pasos.append(
        f"La matriz de banda y nivel de réplicas (tablas {tablas.version}) da, con nivel «{nivel}», la "
        f"categoría {cat} ({NOMBRE_CATEGORIA[cat]}). Su columna «bajo» es el piso de la regla: representa la "
        "amenaza sísmica de fondo de la zona (NSR-10), que no desaparece cuando cesan las réplicas."
    )
    if banda == "colapso" and cat != "D":
        pasos.append("Con R igual a 0 la categoría es siempre D (No ocupar).")
        cat = "D"
    cat_matriz = cat

    # Escalamiento por uso esencial.
    cfg_esencial = p.get("uso_esencial", {})
    if edificacion.esencial:
        uso = USOS.get(edificacion.uso, edificacion.uso).lower()
        if nivel in cfg_esencial.get("niveles_que_escalan", []):
            pasos_esc = int(cfg_esencial.get("pasos", 1))
            nueva = CATEGORIAS[min(ORDEN_CATEGORIA[cat] + pasos_esc, len(CATEGORIAS) - 1)]
            if nueva != cat:
                pasos.append(
                    f"Uso esencial ({uso}) con nivel de réplicas «{nivel}»: la categoría por R sube de {cat} a {nueva}."
                )
            else:
                pasos.append(
                    f"Uso esencial ({uso}) con nivel de réplicas «{nivel}»: la categoría por R ya es {cat}, "
                    "la más restrictiva."
                )
            cat = nueva
        else:
            pasos.append(f"Uso esencial ({uso}): con nivel de réplicas «{nivel}» la categoría por R no sube.")
    cat_escalada = cat

    # Margen de las tipologías sin fragilidad propia: por el sistema declarado o por el tipo de sus elementos.
    margen_aplicado = False
    cfg_margen = p.get("margen_tipologias", {})
    por_sistema = edificacion.sistema in p.get("tipologias_sin_fragilidad_propia", [])
    tipos_propios = sorted(set(tipos or ()) & tipos_sin_fragilidad_propia(tablas))
    if cat == "A" and (por_sistema or tipos_propios) and nivel in cfg_margen.get("niveles_estrictos", []):
        umbral = float(cfg_margen.get("r_casi_uno", 1.0))
        sistema = SISTEMAS.get(edificacion.sistema, edificacion.sistema).lower()
        if por_sistema:
            que = f"Tipología sin fragilidad propia ({sistema})"
        else:
            nombres = ", ".join(TIPOS_ELEMENTO.get(t, t).lower() for t in tipos_propios)
            que = f"Elementos de tipologías sin fragilidad propia ({nombres}) en el sistema «{sistema}»"
        if r < umbral:
            nueva = mas_restrictiva(cat, str(cfg_margen.get("categoria_si_no_cumple", "B")))
            pasos.append(
                f"{que} con nivel de réplicas «{nivel}»: la ocupación normal "
                f"(A) exige R de {_fmt(umbral)} o más; con R = {r_txt} la categoría por R queda en {nueva}."
            )
            margen_aplicado = nueva != cat
            cat = nueva
        else:
            pasos.append(
                f"{que} con nivel de réplicas «{nivel}»: R = {r_txt} alcanza "
                f"el margen de {_fmt(umbral)} y se mantiene la categoría A."
            )
    return _DetalleR(banda, cat_matriz, cat_escalada, cat, margen_aplicado, pasos)


def categoria_por_r(
    r: float, nivel: str, edificacion: Edificacion, tablas: TablasCalibracion, *, tipos: Iterable[str] | None = None
) -> tuple[str, str, list[str]]:
    """Categoría por R: (categoría, banda, explicación).

    Aplica la matriz banda x nivel, el escalamiento por uso esencial y el margen
    de las tipologías sin fragilidad propia, en ese orden. El margen se aplica si
    el sistema es de esas tipologías o si ``tipos`` (los tipos de los elementos
    que entran en R) incluye alguno de sus tipos propios
    (:func:`tipos_sin_fragilidad_propia`), como en un sistema mixto. R = 0 es la
    banda «colapso» y da siempre D. R se redondea a ``DECIMALES_R`` decimales
    antes de clasificarlo; un R fuera de [0, 1] o un nivel desconocido lanzan
    ``ValueError``.
    """
    det = _detalle_por_r(r, nivel, edificacion, tablas, tipos)
    return det.categoria, det.banda, det.explicacion


def _categoria_condicion(c: CondicionPrevalente) -> str:
    codigo = (c.codigo or "").strip()
    if codigo not in CONDICIONES_PREVALENTES:
        raise ValueError(f"Condición que prevalece desconocida: {c.codigo!r}")
    if codigo == "colapso_parcial":
        return "D"
    categoria = (c.categoria or "").strip().upper()
    return categoria if categoria in ("C", "D") else "C"


def categoria_prevalentes(prevalentes: list[CondicionPrevalente]) -> str | None:
    """Categoría que fijan las condiciones que prevalecen sobre R, o ``None`` si no hay.

    Cada condición fija la categoría registrada (C o D); ``colapso_parcial``
    siempre fija D, y una categoría distinta de C o D se toma como C (el mínimo
    de la regla). Un código desconocido lanza ``ValueError``.
    """
    if not prevalentes:
        return None
    return mas_restrictiva(*(_categoria_condicion(c) for c in prevalentes))


def _tope_no_estructural(reglas: dict) -> str:
    tope = str(reglas.get("maxima", "C")).strip().upper()
    if tope not in CATEGORIAS:
        tope = "C"
    return min(tope, "C", key=ORDEN_CATEGORIA.__getitem__)  # nunca D


def _regla_no_estructural(reglas: dict, clave: str, tope: str) -> str:
    cat = str(reglas.get(clave, "")).strip().upper()
    if cat not in CATEGORIAS:
        raise ValueError(f"Regla no estructural inválida en las tablas: {clave} = {reglas.get(clave)!r}")
    return min(cat, tope, key=ORDEN_CATEGORIA.__getitem__)


def _detalle_no_estructural(ne: NoEstructural, tablas: TablasCalibracion) -> tuple[str | None, str, list[str]]:
    reglas = tablas.parametros["no_estructural"]
    tope = _tope_no_estructural(reglas)
    niveles = [ne.nivel] + [el.nivel for el in ne.elementos]
    for n in niveles:
        if n not in NIVELES_NO_ESTRUCTURAL:
            raise ValueError(f"Nivel de daño no estructural inválido: {n!r}")
    nivel = max(niveles, key=NIVELES_NO_ESTRUCTURAL.index)
    riesgo = ne.riesgo_caida or any(el.riesgo_caida for el in ne.elementos)

    cats: list[str] = []
    motivos: list[str] = []
    medidas: list[str] = []
    if riesgo:
        if ne.area_aislable:
            c = _regla_no_estructural(reglas, "riesgo_caida_aislable", tope)
            motivos.append(f"riesgo de caída con área aislable y salidas libres ({c})")
            medidas.append(
                "Aislar el área de caída con barreras y señalización, mantener libres las salidas y retirar o "
                "fijar los elementos que pueden caer."
            )
        else:
            c = _regla_no_estructural(reglas, "riesgo_caida", tope)
            motivos.append(f"riesgo de caída ({c})")
            medidas.append("Retirar o fijar los elementos que pueden caer antes de volver a ocupar.")
        cats.append(c)
    if ne.gas_o_electrico:
        c = _regla_no_estructural(reglas, "gas_o_electrico", tope)
        cats.append(c)
        motivos.append(f"fuga de gas o riesgo eléctrico ({c})")
        medidas.append(
            "Cortar el servicio de gas o de energía antes de ocupar y restablecerlo solo después de la revisión "
            "de la empresa que presta el servicio."
        )
    severo = nivel == "severo"
    if severo or ne.perdida_servicios:
        c = _regla_no_estructural(reglas, "severo_o_sin_servicios", tope)
        cats.append(c)
        if severo:
            motivos.append(f"daño no estructural severo ({c})")
            medidas.append("Reparar o retirar los elementos no estructurales con daño severo.")
        if ne.perdida_servicios:
            motivos.append(f"pérdida de servicios básicos ({c})")
            medidas.append("Restablecer los servicios básicos (agua, energía y saneamiento).")
    if not cats:
        return None, "", []
    registrada = (ne.medida_inmediata or "").strip()
    if registrada:
        if registrada[-1] not in ".!?":
            registrada += "."
        medidas.append(f"Medida registrada por el evaluador: {registrada}")
    return mas_restrictiva(*cats), " ".join(medidas), motivos


def categoria_no_estructural(ne: NoEstructural, tablas: TablasCalibracion) -> tuple[str | None, str]:
    """(categoría o ``None``, texto de la medida inmediata) por el daño no estructural.

    Riesgo de caída: C, o B si el área de caída puede aislarse y las salidas
    quedan libres; gas o riesgo eléctrico: C; daño severo o pérdida de servicios
    básicos: B. El riesgo de caída y el nivel severo se toman del módulo o de
    cualquiera de sus elementos. El resultado nunca es D, aunque las tablas lo
    pidan (tope en C). Un nivel desconocido lanza ``ValueError``.
    """
    cat, medida, _ = _detalle_no_estructural(ne, tablas)
    return cat, medida


def prioridad(categoria: str, edificacion: Edificacion, tablas: TablasCalibracion) -> str:
    """Prioridad de atención (alta, media o baja) según la categoría y si el uso es esencial."""
    if categoria not in CATEGORIAS:
        raise ValueError(f"Categoría desconocida: {categoria!r}")
    clave = "esencial" if edificacion.esencial else "otro"
    return tablas.parametros["prioridad"][categoria][clave]


def _alerta_zona_del_municipio(
    zona: str, zona_municipio: str | None, nivel: str, niveles: dict[str, str] | None
) -> Alerta | None:
    """Advertencia si la zona declarada no es la del municipio y con ella el nivel queda más bajo (o no se sabe)."""
    zm = (zona_municipio or "").strip()
    if not zm or not zona or zona == zm or nivel == NIVELES_REPLICAS[-1]:
        return None
    nivel_mun = (niveles or {}).get(zm)
    nivel_mun = str(nivel_mun).strip().lower() if nivel_mun is not None else None
    if nivel_mun in NIVELES_REPLICAS:
        if NIVELES_REPLICAS.index(nivel_mun) <= NIVELES_REPLICAS.index(nivel):
            return None  # la zona declarada no baja el nivel
        detalle = f"con la zona del municipio el nivel sería «{nivel_mun}», más alto que el usado («{nivel}»)"
    else:
        detalle = "no se conoce el nivel de la zona del municipio para esa fecha"
    return Alerta(
        "zona_distinta_del_municipio",
        coherencia.CODIGOS_ALERTA["zona_distinta_del_municipio"],
        f"La zona de réplicas declarada («{zona}») no es la del municipio («{zm}») y {detalle}. Solo el equipo puede "
        "cambiar la zona: la ficha va a revisión de segundo nivel, que confirma la zona y deja constancia de quién "
        "ordenó el cambio.",
        referencia=zona,
    )


def _causa(final: str, componentes: dict[str, str | None]) -> str:
    """Primera componente, en el orden de ``ORDEN_CAUSA``, cuya categoría es la final."""
    for nombre in ORDEN_CAUSA:
        if componentes.get(nombre) == final:
            return nombre
    raise AssertionError(f"La categoría final {final!r} no coincide con ninguna componente")


# ---------------------------------------------------------------------------
# Ficha completa
# ---------------------------------------------------------------------------


def evaluar(
    inspeccion: Inspeccion,
    tablas: TablasCalibracion,
    niveles: dict[str, str] | None = None,
    ahora: str | None = None,
    *,
    zona_municipio: str | None = None,
) -> Resultado:
    """Calcula la ficha de decisión de una inspección.

    Pasos: nivel de réplicas de la zona, R por piso y dirección (el menor es el
    crítico), categoría por R, condiciones que prevalecen, daño no estructural,
    categoría final (la más restrictiva), causa, medida inmediata, prioridad,
    controles de coherencia y revisión de segundo nivel. La causa es la
    componente que fija la categoría final; en empate prevalente > R >
    margen_tipologia > no_estructural. La medida inmediata solo se escribe si la
    causa es no estructural (con la categoría a la que vuelve, que es la de R y
    las condiciones que prevalecen); si lo no estructural da una categoría pero
    no la fija, sus medidas quedan en la explicación. Sin elementos con Q > 0 no
    hay R: banda "sin_r", alerta bloqueante ``sin_elementos`` y categoría por R C
    (criterio conservador), salvo que otra regla dé D. ``zona_municipio`` (la
    zona de réplicas que la tabla de zonas asigna al municipio) activa la
    advertencia ``zona_distinta_del_municipio`` si la zona declarada es otra y
    baja el nivel. ``ahora`` (ISO 8601) fija ``calculado_en``; si falta se usa
    la hora local. La inspección no se modifica.
    """
    calculado_en = _instante(ahora)
    huella = inspeccion.huella()
    edif = inspeccion.edificacion
    p = tablas.parametros
    pasos: list[str] = []
    alertas: list[Alerta] = []

    # 1. Nivel de réplicas de la zona.
    nivel, alertas_nivel = nivel_replicas_para(inspeccion, niveles, tablas)
    alertas.extend(alertas_nivel)
    zona = (inspeccion.zona_replicas or "").strip()
    if alertas_nivel:
        pasos.append(
            f"La zona de réplicas «{zona or 'sin zona'}» no tiene nivel asignado: se usa el nivel por defecto "
            f"«{nivel}» (criterio conservador)."
        )
    else:
        pasos.append(
            f"Nivel de réplicas de la zona «{zona}» para la fecha de la inspección: «{nivel}». Lo fija el equipo; "
            "el evaluador no calcula probabilidades."
        )
    alerta_zona = _alerta_zona_del_municipio(zona, zona_municipio, nivel, niveles)
    if alerta_zona is not None:
        alertas.append(alerta_zona)
        pasos.append(alerta_zona.mensaje)

    # 2. Índice R y categoría por R.
    r_por_piso = r_por_piso_direccion(inspeccion.elementos, tablas)
    critico = r_critico(r_por_piso)
    margen_aplicado = False
    if critico is None:
        r_min: float | None = None
        piso: int | None = None
        direccion: str | None = None
        banda = "sin_r"
        cat_r = cat_r_sin_margen = CATEGORIA_SIN_R
        alertas.append(
            Alerta(
                "sin_elementos",
                coherencia.CODIGOS_ALERTA["sin_elementos"],
                "No hay elementos con peso Q mayor que cero: no se puede calcular R. La componente de R toma la "
                "categoría C como mínimo (criterio conservador) hasta que se registren los elementos que cargan.",
                referencia=inspeccion.id,
            )
        )
        pasos.append(
            "No hay elementos con peso Q mayor que cero: no se puede calcular R y la componente de R toma la "
            "categoría C como mínimo (criterio conservador)."
        )
    else:
        r_min, piso, direccion = critico.r, critico.piso, critico.direccion
        pasos.append(
            "Índice R (capacidad remanente sobre capacidad original: suma de eta por Q dividida por la suma de Q) "
            f"en {_plural(len(r_por_piso), 'combinación', 'combinaciones')} de piso y dirección; el menor es "
            f"R = {_fmt_r(r_min, tablas)}, en el piso {piso}, dirección {direccion} (piso crítico)."
        )
        tipos_en_r = {e.tipo for e in inspeccion.elementos if q_elemento(e, tablas) > 0.0}
        det = _detalle_por_r(r_min, nivel, edif, tablas, tipos_en_r)
        banda = det.banda
        cat_r = det.categoria
        cat_r_sin_margen = det.categoria_escalada
        margen_aplicado = det.margen_aplicado
        pasos.extend(det.explicacion)

    # 3. Condiciones que prevalecen.
    cat_prev = categoria_prevalentes(inspeccion.prevalentes)
    if cat_prev is None:
        pasos.append("No se registraron condiciones que prevalecen sobre R.")
    else:
        lista = "; ".join(
            f"{CONDICIONES_PREVALENTES[c.codigo.strip()].lower()} ({_categoria_condicion(c)})"
            for c in inspeccion.prevalentes
        )
        pasos.append(f"Condiciones que prevalecen sobre R: {lista}. Fijan por sí solas la categoría {cat_prev}.")

    # 4. Daño no estructural.
    ne = inspeccion.no_estructural if inspeccion.no_estructural is not None else NoEstructural()
    cat_ne, medida_ne, motivos_ne = _detalle_no_estructural(ne, tablas)
    if cat_ne is None:
        pasos.append("El daño no estructural registrado no fija categoría.")
    else:
        pasos.append(
            f"Daño no estructural: {'; '.join(motivos_ne)}. La componente no estructural da la categoría {cat_ne}; "
            "por sí sola nunca lleva a D."
        )

    # 5. Categoría final, causa, medida inmediata y prioridad.
    categoria = mas_restrictiva(cat_r, cat_prev, cat_ne)
    causa = _causa(
        categoria,
        {
            "prevalente": cat_prev,
            "R": cat_r_sin_margen,
            "margen_tipologia": cat_r if margen_aplicado else None,
            "no_estructural": cat_ne,
        },
    )
    texto_causa = "la falta de R (criterio conservador)" if causa == "R" and r_min is None else _TEXTO_CAUSA[causa]
    pasos.append(
        f"Categoría final: {categoria} ({NOMBRE_CATEGORIA[categoria]}), la más restrictiva entre la categoría por R "
        f"({cat_r}), las condiciones que prevalecen ({cat_prev or 'ninguna'}) y el daño no estructural "
        f"({cat_ne or 'ninguna'}); la fija {texto_causa}."
    )
    medida = ""
    if causa == "no_estructural":
        vuelta = mas_restrictiva(cat_r, cat_prev)
        regreso = (
            f"Aplicada y verificada la medida, la categoría vuelve a {vuelta} ({NOMBRE_CATEGORIA[vuelta]}); la "
            "vuelta no es automática: se verifica y se cierra en la plataforma."
        )
        medida = f"{medida_ne} {regreso}"
        if vuelta == "A":
            pasos.append(f"La causa es solo no estructural: basta la medida inmediata escrita en la ficha. {regreso}")
        else:
            otras = "la categoría por R" if cat_prev is None else "la categoría por R y las condiciones que prevalecen"
            pasos.append(
                f"La categoría final la fija el daño no estructural, pero {otras} da {vuelta}: la medida inmediata "
                f"escrita en la ficha no basta para volver a la ocupación normal. {regreso}"
            )
    elif cat_ne is not None:
        pasos.append(
            f"El daño no estructural da {cat_ne}, que no fija la categoría final ({categoria}); sus medidas se "
            f"aplican igual: {medida_ne}"
        )
    prio = prioridad(categoria, edif, tablas)
    uso = USOS.get(edif.uso, edif.uso).lower()
    pasos.append(
        f"Prioridad {prio}: categoría {categoria} en un uso {'esencial' if edif.esencial else 'no esencial'} ({uso})."
    )

    # 6. Controles de coherencia y revisión de segundo nivel.
    resultado = Resultado(
        inspeccion_id=inspeccion.id,
        edificacion_id=edif.id,
        r_min=r_min,
        piso_critico=piso,
        direccion_critica=direccion,
        r_por_piso=r_por_piso,
        banda=banda,
        nivel_replicas=nivel,
        categoria_r=cat_r,
        categoria_prevalentes=cat_prev,
        categoria_no_estructural=cat_ne,
        categoria=categoria,
        causa=causa,
        prioridad=prio,
        medida_inmediata=medida,
        alertas=list(alertas),
        requiere_segundo_nivel=False,
        aviso_provisional=False,
        estado="emitida",
        version_protocolo=VERSION_PROTOCOLO,
        version_tablas=tablas.version,
        calculado_en=calculado_en,
        huella_entrada=huella,
    )
    resultado.alertas = alertas + coherencia.revisar(inspeccion, resultado, tablas)
    if resultado.alertas:
        partes = []
        for severidad, singular, plural in (
            ("bloqueante", "bloqueante", "bloqueantes"),
            ("advertencia", "advertencia", "advertencias"),
            ("informativa", "informativa", "informativas"),
        ):
            n = sum(1 for a in resultado.alertas if a.severidad == severidad)
            if n:
                partes.append(_plural(n, singular, plural))
        pasos.append(
            f"Controles de coherencia: {_plural(len(resultado.alertas), 'alerta', 'alertas')} ({', '.join(partes)}); "
            "cada alerta se resuelve o se justifica antes de la firma."
        )
    else:
        pasos.append("Controles de coherencia: sin alertas.")

    requiere = revision.requiere_revision(resultado, tablas)
    aviso = requiere and categoria in p.get("aviso_provisional", {}).get("categorias", [])
    resultado.requiere_segundo_nivel = requiere
    resultado.aviso_provisional = aviso
    resultado.estado = "en_revision" if requiere else "emitida"
    if requiere:
        plazo = float(p.get("revision_segundo_nivel", {}).get("plazo_horas", 24))
        motivos = " y ".join(revision.motivos_revision(resultado, tablas))
        texto = (
            f"La ficha requiere revisión de segundo nivel en un plazo máximo de {plazo:g} h ({motivos}); prevalece "
            "la categoría más restrictiva entre el evaluador y el revisor."
        )
        if aviso:
            tipo_aviso = "no ocupación" if ORDEN_CATEGORIA[categoria] >= ORDEN_CATEGORIA["C"] else "uso restringido"
            texto += f" Mientras tanto se entrega un aviso provisional escrito de {tipo_aviso}."
        pasos.append(texto)
    else:
        pasos.append(
            f"La ficha no requiere revisión de segundo nivel: categoría {categoria} sin alertas de advertencia "
            "ni bloqueantes."
        )
    pasos.append("La decisión final la toma la autoridad competente; esta ficha aporta el soporte técnico.")
    resultado.explicacion = pasos
    return resultado
