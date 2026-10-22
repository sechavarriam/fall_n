# SPDX-License-Identifier: GPL-3.0-or-later
"""Lectura de los envíos del formulario pre-CaRe v0-lab (ODK Central, API OData).

Convierte el JSON de un envío del formulario ``care_v0lab`` (ver ``formulario``)
en una ``modelo.Inspeccion``. El formato es el que devuelve la API OData de ODK
Central con ``$expand=*``::

    GET /v1/projects/{proyecto}/forms/care_v0lab.svc/Submissions?$expand=*
    GET /v1/projects/{proyecto}/forms/care_v0lab.svc/Submissions('uuid:...')?$expand=*

Reglas del formato:

- El documento es ``{"@odata.context": "...", "value": [envío, ...]}`` o
  directamente el objeto de un envío.
- ``__id`` es el instanceID del envío (``"uuid:..."``) y pasa a ser
  ``Inspeccion.id``; si falta se usa ``meta.instanceID``. ``__system`` trae los
  metadatos del servidor; de ahí se toma ``formVersion``.
- Cada grupo del formulario es un objeto anidado (``"edificacion": {...}``) y
  cada repetición, una lista de objetos dentro de su grupo (``"elementos":
  [...]``, ``"no_estructural": {"ne_elementos": [...]}``). Cada entrada de una
  repetición trae su propio ``__id``, que la captura no usa.
- Un ``geopoint`` es GeoJSON: ``{"type": "Point", "coordinates": [lon, lat,
  alt], "properties": {"accuracy": ...}}``; primero va la longitud.
- Un ``select_one`` es el código de la opción; un ``select_multiple`` es texto
  con los códigos separados por espacios (``"agua energia"``).
- ``integer`` y ``decimal`` son números JSON, ``date`` es ``"AAAA-MM-DD"``,
  ``image`` es el nombre del archivo adjunto; un campo sin respuesta o no
  relevante vale ``null`` (o no aparece).

Ejemplo abreviado::

    {"@odata.context": "https://central.example.org/v1/projects/1/forms/care_v0lab.svc/$metadata#Submissions",
     "value": [{
       "__id": "uuid:6f1c...",
       "evaluador": {"evaluador_id": "EV-01", "evaluador_nombre": "...", "rol": "ingeniero",
                     "matricula": "05202-000000", "entidad": "..."},
       "edificacion": {"edificacion_id": "EDI-...", "departamento": "27", "municipio": "27001",
                       "uso": "educativa", "sistema": "portico_cr", "taxonomia_gem": "CR+CIP/LFM/HEX:3",
                       "pisos": 3, "epoca": "ccsr84",
                       "ubicacion": {"type": "Point", "coordinates": [-76.639, 5.684, 43.0]}, ...},
       "evento": {"evento_id": "SGC-20260810", "fecha_inspeccion": "2026-10-21",
                  "zona_replicas": "pacifico_centro"},
       "condiciones": {"hay_prevalentes": "no", "prevalentes": []},
       "elementos": [{"piso": 1, "direccion": "X", "etiqueta": "C-A1", "tipo": "columna_ductil",
                      "clase": "II", "q": null, "foto": "1792591200000.jpg", ...}],
       "no_estructural": {"ne_elementos": [], "ne_riesgo_caida": "no", "ne_gas_electrico": "no",
                          "ne_nivel": "ninguno", "ne_servicios": "ninguno", ...},
       "observaciones": null,
       "__system": {"formVersion": "2026102101", ...}}]}

Valores derivados: el nombre del municipio y el del departamento salen del
código DIVIPOLA; si ``evento.zona_replicas`` viene vacía se toma la zona del
municipio; el identificador de cada elemento es ``P<piso>-<dirección>-<etiqueta>``
(o, sin etiqueta, su número de orden en la repetición con dos cifras: ``P1-X-03``);
las respuestas «si»/«no» pasan a booleanos; ``perdida_servicios`` es verdadero
si ``ne_servicios`` trae algún servicio distinto de «ninguno»; las fotografías
van a las listas ``fotos`` y a ``fotos_generales`` (claves ``fachada`` y
``relacion_muro_columna``).

``validar_envio`` devuelve los errores legibles (lista vacía si el envío es
válido) y ``leer_envio`` lanza ``ErrorEnvio`` con esa lista si no lo es. Las
entradas de una repetición se numeran desde 1, como en ODK (``elementos #3`` es
la tercera). La captura repite las restricciones del formulario que ODK Central
no aplica en su API: la fecha de la inspección no puede ser posterior a la
recepción del envío (``__system.submissionDate``, en hora de Colombia; sin ese
dato, posterior a hoy), porque el formulario la limita con ``. <= today()`` y
eso depende del reloj del teléfono; y el nudo no lleva Q (no entra en R). Un
archivo que no está en UTF-8 o no se puede leer es un error legible, no una
excepción. No son errores de captura, porque los señala ``coherencia.revisar``
como alertas: la falta de fotografías, la matrícula ausente del ingeniero y un
tipo de elemento que no corresponde al sistema. La tabla completa de campos está
en ``care/casos/README.md``.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import formulario
from .modelo import (
    CondicionPrevalente,
    Edificacion,
    Elemento,
    ElementoNoEstructural,
    Evaluador,
    Inspeccion,
    NoEstructural,
)

ORIGEN = "odk"
ZONA_HORARIA = timezone(timedelta(hours=-5))
"""Hora legal de Colombia (UTC-5, sin horario de verano)."""
TIPOS_SIN_Q: tuple[str, ...] = formulario.TIPOS_SIN_Q
"""Tipos que no entran en R (peso 0): no llevan Q (en el formulario la pregunta no es relevante)."""

LIMITES_COLOMBIA: dict[str, float] = {"lat_min": -4.3, "lat_max": 16.0, "lon_min": -82.0, "lon_max": -66.8}
"""Rectángulo que contiene el territorio colombiano (continente, islas y cayos)."""

CAMPOS_USADOS: dict[str, str] = {
    "evaluador": "group",
    "evaluador/evaluador_id": "text",
    "evaluador/evaluador_nombre": "text",
    "evaluador/rol": "select_one roles",
    "evaluador/matricula": "text",
    "evaluador/entidad": "text",
    "edificacion": "group",
    "edificacion/edificacion_id": "text",
    "edificacion/edificacion_nombre": "text",
    "edificacion/departamento": "select_one departamentos",
    "edificacion/municipio": "select_one municipios",
    "edificacion/uso": "select_one usos",
    "edificacion/sistema": "select_one sistemas",
    "edificacion/taxonomia_gem": "text",
    "edificacion/pisos": "integer",
    "edificacion/epoca": "select_one epocas",
    "edificacion/ubicacion": "geopoint",
    "edificacion/foto_fachada": "image",
    "edificacion/foto_relacion_muro_columna": "image",
    "evento": "group",
    "evento/evento_id": "text",
    "evento/fecha_inspeccion": "date",
    "evento/zona_replicas": "select_one zonas",
    "condiciones": "group",
    "condiciones/hay_prevalentes": "select_one si_no",
    "condiciones/prevalentes": "repeat",
    "condiciones/prevalentes/prevalente_codigo": "select_one condiciones_prevalentes",
    "condiciones/prevalentes/prevalente_categoria": "select_one categorias_prevalentes",
    "condiciones/prevalentes/prevalente_descripcion": "text",
    "condiciones/prevalentes/prevalente_foto": "image",
    "elementos": "repeat",
    "elementos/piso": "integer",
    "elementos/direccion": "select_one direcciones",
    "elementos/etiqueta": "text",
    "elementos/tipo": "select_one tipos_elemento",
    "elementos/clase": "select_one clases",
    "elementos/q": "decimal",
    "elementos/foto": "image",
    "elementos/foto_detalle": "image",
    "elementos/observaciones_elemento": "text",
    "no_estructural": "group",
    "no_estructural/ne_elementos": "repeat",
    "no_estructural/ne_elementos/ne_tipo": "select_one tipos_no_estructural",
    "no_estructural/ne_elementos/ne_nivel_elemento": "select_one niveles_no_estructural",
    "no_estructural/ne_elementos/ne_riesgo_caida_elemento": "select_one si_no",
    "no_estructural/ne_elementos/ne_foto_elemento": "image",
    "no_estructural/ne_riesgo_caida": "select_one si_no",
    "no_estructural/ne_area_aislable": "select_one si_no",
    "no_estructural/ne_gas_electrico": "select_one si_no",
    "no_estructural/ne_nivel": "select_one niveles_no_estructural",
    "no_estructural/ne_servicios": "select_multiple servicios",
    "no_estructural/ne_medida_inmediata": "text",
    "no_estructural/ne_foto": "image",
    "observaciones": "text",
}
"""Campos del formulario que lee la captura: ruta → tipo XLSForm (con su lista de opciones).

Toda lectura pasa por esta tabla, y las pruebas comprueban que cada campo existe
en ``formulario`` con el mismo tipo y la misma lista.
"""

CAMPOS_ODATA: dict[str, str] = {
    "__id": "instanceID del envío (Inspeccion.id)",
    "meta/instanceID": "respaldo de __id si este falta",
    "__system/formVersion": "versión del formulario (Inspeccion.version_formulario)",
    "__system/submissionDate": "recepción del envío en ODK Central (límite de la fecha de la inspección)",
}
"""Campos que añade ODK Central (no son preguntas del formulario)."""


class ErrorEnvio(ValueError):
    """El envío no se puede convertir en una inspección; ``errores`` dice por qué."""

    def __init__(self, errores: list[str]) -> None:
        self.errores = list(errores)
        super().__init__("Envío no válido:\n- " + "\n- ".join(self.errores))


# ---------------------------------------------------------------------------
# Lectura tipada de campos
# ---------------------------------------------------------------------------


def _tipo_json(v: Any) -> str:
    if isinstance(v, bool):
        return "booleano"
    if isinstance(v, (int, float)):
        return "número"
    if isinstance(v, str):
        return "texto"
    if isinstance(v, list):
        return "lista"
    if isinstance(v, dict):
        return "objeto"
    return "null" if v is None else type(v).__name__


def _es_numero(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # entero JSON demasiado grande para un número de coma flotante
        return False


def _corto(v: Any, n: int = 40) -> str:
    """repr de un valor, recortado para los mensajes de error."""
    texto = repr(v)
    return texto if len(texto) <= n else texto[: n - 1] + "…"


def dia_de_recepcion(sistema_odk: Any) -> date | None:
    """Día (hora de Colombia) en que ODK Central recibió el envío, o ``None`` si no se sabe."""
    texto = sistema_odk.get("submissionDate") if isinstance(sistema_odk, dict) else None
    if not isinstance(texto, str) or not texto.strip():
        return None
    try:
        dt = datetime.fromisoformat(texto.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # ODK Central guarda las fechas del servidor en UTC
    return dt.astimezone(ZONA_HORARIA).date()


class _Lector:
    """Lee los campos declarados en ``CAMPOS_USADOS`` y acumula los errores."""

    def __init__(self) -> None:
        self.errores: list[str] = []

    def error(self, donde: str, mensaje: str) -> None:
        self.errores.append(f"{donde}: {mensaje}")

    @staticmethod
    def _declarado(ruta: str, tipo: str) -> tuple[str, str | None]:
        """Clave JSON y lista de opciones de un campo declarado con el tipo dado."""
        partes = CAMPOS_USADOS[ruta].split()
        if partes[0] != tipo:
            raise TypeError(f"{ruta} está declarado como {CAMPOS_USADOS[ruta]!r}, no como {tipo!r}")
        return ruta.rsplit("/", 1)[-1], (partes[1] if len(partes) > 1 else None)

    @staticmethod
    def _donde(ruta: str, base: str | None) -> str:
        return f"{base}.{ruta.rsplit('/', 1)[-1]}" if base else ruta.replace("/", ".")

    def _texto(self, obj: dict[str, Any], clave: str, donde: str, obligatorio: bool) -> str | None:
        v = obj.get(clave)
        if v is None or (isinstance(v, str) and not v.strip()):
            if obligatorio:
                self.error(donde, "falta el dato (campo obligatorio)")
            return None
        if not isinstance(v, str):
            self.error(donde, f"debe ser texto, no {_tipo_json(v)}")
            return None
        return v.strip()

    # -- bloques -------------------------------------------------------------
    def grupo(self, obj: dict[str, Any], ruta: str) -> dict[str, Any] | None:
        clave, _ = self._declarado(ruta, "group")
        donde = self._donde(ruta, None)
        v = obj.get(clave)
        if v is None:
            self.error(donde, "falta el grupo")
            return None
        if not isinstance(v, dict):
            self.error(donde, f"el grupo debe ser un objeto JSON, no {_tipo_json(v)}")
            return None
        return v

    def repeticion(self, obj: dict[str, Any], ruta: str) -> list[tuple[int, str, dict[str, Any]]]:
        """Entradas de una repetición como (número desde 1, ubicación, objeto)."""
        clave, _ = self._declarado(ruta, "repeat")
        donde = self._donde(ruta, None)
        v = obj.get(clave)
        if v is None:
            return []
        if not isinstance(v, list):
            self.error(donde, f"la repetición debe ser una lista JSON, no {_tipo_json(v)}")
            return []
        entradas = []
        for i, x in enumerate(v, start=1):
            if isinstance(x, dict):
                entradas.append((i, f"{donde} #{i}", x))
            else:
                self.error(f"{donde} #{i}", f"cada entrada debe ser un objeto JSON, no {_tipo_json(x)}")
        return entradas

    # -- preguntas -------------------------------------------------------------
    def texto(self, obj: dict[str, Any], ruta: str, base: str | None = None, obligatorio: bool = False) -> str | None:
        clave, _ = self._declarado(ruta, "text")
        return self._texto(obj, clave, self._donde(ruta, base), obligatorio)

    def foto(self, obj: dict[str, Any], ruta: str, base: str | None = None) -> str | None:
        clave, _ = self._declarado(ruta, "image")
        return self._texto(obj, clave, self._donde(ruta, base), obligatorio=False)

    def opcion(self, obj: dict[str, Any], ruta: str, base: str | None = None, obligatorio: bool = True) -> str | None:
        clave, lista = self._declarado(ruta, "select_one")
        donde = self._donde(ruta, base)
        v = self._texto(obj, clave, donde, obligatorio)
        if v is None:
            return None
        validas = formulario.opciones(lista or "")
        if v not in validas:
            self.error(donde, f"{v!r} no es una opción válida (opciones: {', '.join(validas)})")
            return None
        return v

    def si_no(self, obj: dict[str, Any], ruta: str, base: str | None = None, obligatorio: bool = True) -> bool | None:
        if self._declarado(ruta, "select_one")[1] != "si_no":
            raise TypeError(f"{ruta} no usa la lista si_no")
        v = self.opcion(obj, ruta, base, obligatorio)
        return None if v is None else v == "si"

    def multiple(
        self, obj: dict[str, Any], ruta: str, base: str | None = None, excluyente: str | None = None
    ) -> list[str] | None:
        clave, lista = self._declarado(ruta, "select_multiple")
        donde = self._donde(ruta, base)
        v = self._texto(obj, clave, donde, obligatorio=True)
        if v is None:
            return None
        codigos = v.split()
        validas = formulario.opciones(lista or "")
        invalidas = [c for c in codigos if c not in validas]
        if invalidas:
            self.error(
                donde,
                f"opciones no válidas: {', '.join(map(repr, invalidas))} "
                f"(opciones: {', '.join(validas)}, separadas por espacios)",
            )
            return None
        if len(set(codigos)) != len(codigos):
            self.error(donde, "hay opciones repetidas")
            return None
        if excluyente and excluyente in codigos and len(codigos) > 1:
            self.error(donde, f"«{excluyente}» no puede ir junto con otras opciones")
            return None
        return codigos

    def entero(
        self,
        obj: dict[str, Any],
        ruta: str,
        base: str | None = None,
        minimo: int | None = None,
        maximo: int | None = None,
    ) -> int | None:
        clave, _ = self._declarado(ruta, "integer")
        donde = self._donde(ruta, base)
        v = obj.get(clave)
        if v is None:
            self.error(donde, "falta el dato (campo obligatorio)")
            return None
        if not _es_numero(v) or (isinstance(v, float) and not v.is_integer()):
            self.error(donde, f"debe ser un número entero finito, no {_tipo_json(v)} {_corto(v)}")
            return None
        n = int(v)
        if (minimo is not None and n < minimo) or (maximo is not None and n > maximo):
            limites = f"estar entre {minimo} y {maximo}" if maximo is not None else f"ser mayor o igual que {minimo}"
            self.error(donde, f"{n} no es válido: debe {limites}")
            return None
        return n

    def decimal(self, obj: dict[str, Any], ruta: str, base: str | None = None, minimo: float | None = None) -> float | None:
        clave, _ = self._declarado(ruta, "decimal")
        donde = self._donde(ruta, base)
        v = obj.get(clave)
        if v is None:
            return None
        if not _es_numero(v):
            self.error(donde, f"debe ser un número finito, no {_tipo_json(v)} {_corto(v)}")
            return None
        if minimo is not None and v < minimo:
            self.error(donde, f"{v} no es válido: debe ser mayor o igual que {minimo}")
            return None
        return float(v)

    def fecha(self, obj: dict[str, Any], ruta: str) -> str | None:
        clave, _ = self._declarado(ruta, "date")
        donde = self._donde(ruta, None)
        v = self._texto(obj, clave, donde, obligatorio=True)
        if v is None:
            return None
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            self.error(donde, f"{v!r} no es una fecha con el formato AAAA-MM-DD")
            return None
        try:
            date.fromisoformat(v)
        except ValueError:
            self.error(donde, f"{v!r} no es una fecha válida")
            return None
        return v

    def geopunto(self, obj: dict[str, Any], ruta: str) -> tuple[float, float] | None:
        """(latitud, longitud) de un geopunto GeoJSON; ``None`` y error si falta o es inválido."""
        clave, _ = self._declarado(ruta, "geopoint")
        donde = self._donde(ruta, None)
        formato = 'se esperaba {"type": "Point", "coordinates": [longitud, latitud, altitud]}'
        v = obj.get(clave)
        if v is None:
            self.error(donde, f"faltan las coordenadas ({formato})")
            return None
        if not isinstance(v, dict) or v.get("type") != "Point":
            self.error(donde, f"el geopunto no es un punto GeoJSON ({formato})")
            return None
        c = v.get("coordinates")
        if not isinstance(c, list) or not 2 <= len(c) <= 3 or not all(_es_numero(x) for x in c):
            self.error(donde, f"faltan las coordenadas o no son números ({formato})")
            return None
        lon, lat = float(c[0]), float(c[1])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            self.error(donde, f"coordenadas fuera de rango: latitud {lat}, longitud {lon}")
            return None
        lim = LIMITES_COLOMBIA
        if not (lim["lat_min"] <= lat <= lim["lat_max"] and lim["lon_min"] <= lon <= lim["lon_max"]):
            self.error(
                donde,
                f"el punto (latitud {lat}, longitud {lon}) queda fuera de Colombia; "
                "en GeoJSON va primero la longitud",
            )
            return None
        return lat, lon


# ---------------------------------------------------------------------------
# Interpretación de un envío
# ---------------------------------------------------------------------------


def _interpretar(env: Any) -> tuple[Inspeccion | None, list[str]]:
    """Inspección y errores de un envío suelto (sin el envoltorio OData)."""
    if not isinstance(env, dict):
        return None, [f"el envío debe ser un objeto JSON, no {_tipo_json(env)}"]
    lector = _Lector()

    # -- identificación y versión (campos de ODK Central) ----------------------
    meta = env.get("meta") if isinstance(env.get("meta"), dict) else {}
    ident = env.get("__id") or meta.get("instanceID")
    if not isinstance(ident, str) or not ident.strip():
        lector.error("__id", "falta el identificador del envío (instanceID)")
        ident = ""
    sistema_odk = env.get("__system") if isinstance(env.get("__system"), dict) else {}
    version = sistema_odk.get("formVersion")
    version = str(version).strip() if version is not None else ""

    # -- evaluador -----------------------------------------------------------
    datos_evaluador: dict[str, Any] = {}
    g = lector.grupo(env, "evaluador")
    if g is not None:
        datos_evaluador = dict(
            id=lector.texto(g, "evaluador/evaluador_id", obligatorio=True),
            nombre=lector.texto(g, "evaluador/evaluador_nombre", obligatorio=True),
            rol=lector.opcion(g, "evaluador/rol"),
            matricula=lector.texto(g, "evaluador/matricula"),
            entidad=lector.texto(g, "evaluador/entidad") or "",
        )

    # -- edificación ---------------------------------------------------------
    datos_edificacion: dict[str, Any] = {}
    municipio: formulario.Municipio | None = None
    pisos: int | None = None
    fotos_generales: dict[str, list[str]] = {}
    g = lector.grupo(env, "edificacion")
    if g is not None:
        codigo = lector.opcion(g, "edificacion/municipio")
        municipio = formulario.MUNICIPIOS[codigo] if codigo else None
        departamento = lector.opcion(g, "edificacion/departamento", obligatorio=False)
        if municipio is not None and departamento is not None and departamento != municipio.departamento:
            lector.error(
                "edificacion.departamento",
                f"el municipio {municipio.divipola} ({municipio.nombre}) es del departamento "
                f"{municipio.departamento} ({formulario.DEPARTAMENTOS[municipio.departamento]}), no del {departamento}",
            )
        pisos = lector.entero(g, "edificacion/pisos", minimo=1, maximo=formulario.PISOS_MAX)
        punto = lector.geopunto(g, "edificacion/ubicacion")
        datos_edificacion = dict(
            id=lector.texto(g, "edificacion/edificacion_id", obligatorio=True),
            nombre=lector.texto(g, "edificacion/edificacion_nombre", obligatorio=True),
            municipio_divipola=codigo,
            municipio=municipio.nombre if municipio else None,
            departamento=formulario.DEPARTAMENTOS[municipio.departamento] if municipio else None,
            uso=lector.opcion(g, "edificacion/uso"),
            sistema=lector.opcion(g, "edificacion/sistema"),
            taxonomia_gem=lector.texto(g, "edificacion/taxonomia_gem", obligatorio=True),
            pisos=pisos,
            epoca=lector.opcion(g, "edificacion/epoca"),
            lat=punto[0] if punto else None,
            lon=punto[1] if punto else None,
        )
        for proposito, ruta in (
            ("fachada", "edificacion/foto_fachada"),
            ("relacion_muro_columna", "edificacion/foto_relacion_muro_columna"),
        ):
            foto = lector.foto(g, ruta)
            if foto:
                fotos_generales[proposito] = [foto]

    # -- evento y zona de réplicas -------------------------------------------
    evento_id = fecha = zona = None
    g = lector.grupo(env, "evento")
    if g is not None:
        evento_id = lector.texto(g, "evento/evento_id", obligatorio=True)
        fecha = lector.fecha(g, "evento/fecha_inspeccion")
        if fecha is not None:
            limite = dia_de_recepcion(sistema_odk)
            referencia = "la recepción del envío en ODK Central"
            if limite is None:
                limite, referencia = datetime.now(ZONA_HORARIA).date(), "hoy"
            if date.fromisoformat(fecha) > limite:
                lector.error(
                    "evento.fecha_inspeccion",
                    f"la fecha {fecha} es posterior a {referencia} ({limite.isoformat()}, hora de Colombia): revise el "
                    "reloj del teléfono (el formulario no acepta fechas posteriores a hoy)",
                )
                fecha = None
        zona = lector.opcion(g, "evento/zona_replicas", obligatorio=False)
    if not zona:
        zona = municipio.zona if municipio else ""

    # -- condiciones que prevalecen ------------------------------------------
    prevalentes: list[CondicionPrevalente] = []
    g = lector.grupo(env, "condiciones")
    if g is not None:
        hay = lector.si_no(g, "condiciones/hay_prevalentes")
        entradas = lector.repeticion(g, "condiciones/prevalentes")
        if hay is False and entradas:
            lector.error("condiciones.prevalentes", "trae condiciones registradas, pero hay_prevalentes es «no»")
        if hay is True and not entradas:
            lector.error("condiciones.prevalentes", "hay_prevalentes es «si», pero no se registró ninguna condición")
        for _, donde, p in entradas:
            foto = lector.foto(p, "condiciones/prevalentes/prevalente_foto", donde)
            prevalentes.append(
                CondicionPrevalente(
                    codigo=lector.opcion(p, "condiciones/prevalentes/prevalente_codigo", donde),
                    categoria=lector.opcion(p, "condiciones/prevalentes/prevalente_categoria", donde),
                    descripcion=lector.texto(p, "condiciones/prevalentes/prevalente_descripcion", donde) or "",
                    fotos=[foto] if foto else [],
                )
            )

    # -- elementos estructurales ---------------------------------------------
    elementos: list[Elemento] = []
    vistos: dict[str, str] = {}
    for i, donde, e in lector.repeticion(env, "elementos"):
        piso = lector.entero(e, "elementos/piso", donde, minimo=1)
        if piso is not None and pisos is not None and piso > pisos:
            lector.error(f"{donde}.piso", f"el piso {piso} supera el número de pisos de la edificación ({pisos})")
        direccion = lector.opcion(e, "elementos/direccion", donde)
        etiqueta = lector.texto(e, "elementos/etiqueta", donde)
        sufijo = etiqueta if etiqueta else f"{i:02d}"
        ident_elemento = f"P{piso}-{direccion}-{sufijo}"
        if piso is not None and direccion is not None:
            if ident_elemento in vistos:
                lector.error(
                    donde,
                    f"el elemento {ident_elemento!r} ya se registró en {vistos[ident_elemento]} "
                    "(mismo piso, dirección y etiqueta)",
                )
            else:
                vistos[ident_elemento] = donde
        fotos = [lector.foto(e, "elementos/foto", donde), lector.foto(e, "elementos/foto_detalle", donde)]
        tipo = lector.opcion(e, "elementos/tipo", donde)
        clase = lector.opcion(e, "elementos/clase", donde)
        q = lector.decimal(e, "elementos/q", donde, minimo=0.0)
        if tipo in TIPOS_SIN_Q and q is not None:
            lector.error(f"{donde}.q", "el nudo no entra en R (peso 0) y no lleva Q: deje el campo vacío")
        elementos.append(
            Elemento(
                id=ident_elemento,
                piso=piso,  # type: ignore[arg-type]  # si es None, hay error y no se construye la inspección
                direccion=direccion,  # type: ignore[arg-type]
                tipo=tipo,  # type: ignore[arg-type]
                clase=clase,  # type: ignore[arg-type]
                q=q,
                fotos=[f for f in fotos if f],
                observaciones=lector.texto(e, "elementos/observaciones_elemento", donde) or "",
            )
        )

    # -- daño no estructural -------------------------------------------------
    no_estructural: NoEstructural | None = None
    g = lector.grupo(env, "no_estructural")
    if g is not None:
        ne_elementos: list[ElementoNoEstructural] = []
        for _, donde, x in lector.repeticion(g, "no_estructural/ne_elementos"):
            foto = lector.foto(x, "no_estructural/ne_elementos/ne_foto_elemento", donde)
            ne_elementos.append(
                ElementoNoEstructural(
                    tipo=lector.opcion(x, "no_estructural/ne_elementos/ne_tipo", donde),  # type: ignore[arg-type]
                    nivel=lector.opcion(x, "no_estructural/ne_elementos/ne_nivel_elemento", donde),  # type: ignore[arg-type]
                    riesgo_caida=bool(lector.si_no(x, "no_estructural/ne_elementos/ne_riesgo_caida_elemento", donde)),
                    fotos=[foto] if foto else [],
                )
            )
        riesgo = lector.si_no(g, "no_estructural/ne_riesgo_caida")
        if riesgo is False and any(x.riesgo_caida for x in ne_elementos):
            lector.error(
                "no_estructural.ne_riesgo_caida", "es «no», pero hay elementos no estructurales que pueden caer"
            )
        aislable = lector.si_no(g, "no_estructural/ne_area_aislable") if riesgo else False
        servicios = lector.multiple(g, "no_estructural/ne_servicios", excluyente="ninguno") or []
        foto = lector.foto(g, "no_estructural/ne_foto")
        no_estructural = NoEstructural(
            elementos=ne_elementos,
            riesgo_caida=bool(riesgo),
            area_aislable=bool(aislable),
            gas_o_electrico=bool(lector.si_no(g, "no_estructural/ne_gas_electrico")),
            nivel=lector.opcion(g, "no_estructural/ne_nivel") or "",
            perdida_servicios=any(s != "ninguno" for s in servicios),
            medida_inmediata=lector.texto(g, "no_estructural/ne_medida_inmediata") or "",
            fotos=[foto] if foto else [],
        )

    observaciones = lector.texto(env, "observaciones") or ""

    if lector.errores:
        return None, lector.errores
    assert no_estructural is not None and evento_id is not None and fecha is not None
    inspeccion = Inspeccion(
        id=ident.strip(),
        edificacion=Edificacion(**datos_edificacion),
        evaluador=Evaluador(**datos_evaluador),
        evento_id=evento_id,
        fecha=fecha,
        zona_replicas=zona,
        elementos=elementos,
        prevalentes=prevalentes,
        no_estructural=no_estructural,
        fotos_generales=fotos_generales,
        version_formulario=version,
        observaciones=observaciones,
        origen=ORIGEN,
    )
    return inspeccion, []


# ---------------------------------------------------------------------------
# Interfaz pública
# ---------------------------------------------------------------------------


def _cargar(origen: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(origen, dict):
        return origen
    if isinstance(origen, (str, Path)):
        ruta = Path(origen)
        try:
            datos = json.loads(ruta.read_text(encoding="utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise ErrorEnvio([texto_no_utf8(ruta.name, exc)]) from exc
        except OSError as exc:
            raise ErrorEnvio([f"{ruta.name}: no se pudo leer el archivo ({exc.strerror or exc})"]) from exc
        except json.JSONDecodeError as exc:
            raise ErrorEnvio([f"{ruta.name}: no es un JSON válido ({exc})"]) from exc
        if not isinstance(datos, dict):
            raise ErrorEnvio([f"{ruta.name}: el documento debe ser un objeto JSON, no {_tipo_json(datos)}"])
        return datos
    raise TypeError(f"origen debe ser una ruta o un dict, no {type(origen).__name__}")


def texto_no_utf8(nombre: str, exc: UnicodeDecodeError) -> str:
    """Error legible para un envío que no está en UTF-8."""
    byte = exc.object[exc.start] if exc.start < len(exc.object) else None
    detalle = f"byte {byte:#04x} en la posición {exc.start}" if isinstance(byte, int) else f"posición {exc.start}"
    return (
        f"{nombre}: el archivo no está en UTF-8 ({detalle}); ODK Central entrega los envíos en UTF-8: "
        "vuelva a descargarlo o guárdelo en UTF-8"
    )


def _envios(d: dict[str, Any]) -> tuple[list[Any], list[str]]:
    """Envíos de una respuesta OData (``{"value": [...]}``) o de un envío suelto."""
    if "value" in d and "__id" not in d:
        valor = d["value"]
        if not isinstance(valor, list):
            return [], ["value: debe ser la lista de envíos de la respuesta OData"]
        if not valor:
            return [], ["value: la respuesta OData no trae envíos"]
        return valor, []
    return [d], []


def _con_prefijo(k: int, total: int, errores: list[str]) -> list[str]:
    return [f"value #{k}: {m}" for m in errores] if total > 1 else errores


def validar_envio(d: dict[str, Any]) -> list[str]:
    """Errores legibles del envío (o de cada envío de una respuesta OData); vacía si es válido."""
    if not isinstance(d, dict):
        return [f"el envío debe ser un objeto JSON, no {_tipo_json(d)}"]
    envios, errores = _envios(d)
    if errores:
        return errores
    return [m for k, e in enumerate(envios, start=1) for m in _con_prefijo(k, len(envios), _interpretar(e)[1])]


def leer_envio(origen: Path | str | dict[str, Any]) -> Inspeccion:
    """Inspección de un envío (archivo JSON o dict); lanza ``ErrorEnvio`` si no es válido.

    Acepta un envío suelto o una respuesta OData con un solo envío en ``value``
    (una respuesta con varios se lee con :func:`leer_envios` o se divide con
    :func:`separar_envios`; la orden ``procesar`` la divide sola).
    """
    d = _cargar(origen)
    envios, errores = _envios(d)
    if errores:
        raise ErrorEnvio(errores)
    if len(envios) != 1:
        raise ErrorEnvio(
            [
                f"value: la respuesta trae {len(envios)} envíos; procese cada uno por separado "
                "(«python -m precare procesar» divide estas respuestas sola) o use captura.leer_envios"
            ]
        )
    inspeccion, errores = _interpretar(envios[0])
    if errores:
        raise ErrorEnvio(errores)
    assert inspeccion is not None
    return inspeccion


def separar_envios(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Divide una respuesta OData con varios envíos en respuestas de un envío cada una (con el mismo contexto).

    Un envío suelto o una respuesta con uno solo vuelve tal cual, en una lista de
    un elemento; una respuesta mal formada también (la captura dará el error).
    """
    if isinstance(d, dict) and "value" in d and "__id" not in d and isinstance(d["value"], list) and len(d["value"]) > 1:
        return [{**{k: v for k, v in d.items() if k != "value"}, "value": [envio]} for envio in d["value"]]
    return [d]


def leer_envios(origen: Path | str | dict[str, Any]) -> list[Inspeccion]:
    """Inspecciones de todos los envíos de una respuesta OData; ``ErrorEnvio`` si alguno falla."""
    d = _cargar(origen)
    envios, errores = _envios(d)
    if errores:
        raise ErrorEnvio(errores)
    inspecciones: list[Inspeccion] = []
    todos: list[str] = []
    for k, e in enumerate(envios, start=1):
        inspeccion, errores = _interpretar(e)
        if errores:
            todos.extend(_con_prefijo(k, len(envios), errores))
        elif inspeccion is not None:
            inspecciones.append(inspeccion)
    if todos:
        raise ErrorEnvio(todos)
    return inspecciones


__all__ = [
    "CAMPOS_USADOS",
    "CAMPOS_ODATA",
    "ErrorEnvio",
    "dia_de_recepcion",
    "leer_envio",
    "leer_envios",
    "separar_envios",
    "texto_no_utf8",
    "validar_envio",
]
