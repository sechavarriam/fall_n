# SPDX-License-Identifier: GPL-3.0-or-later
"""Línea de órdenes del prototipo de laboratorio pre-CaRe v0-lab.

Se corre desde ``care/`` (o con ``care`` en ``PYTHONPATH``)::

    python -m precare formulario  [--directorio DIR]
    python -m precare replicas    [--fecha AAAA-MM-DD] [--zonas CSV] [--json]
    python -m precare procesar    ENVIO.json [ENVIO.json ...] --base BASE.sqlite [--docs DIR] [--sin-pdf]
    python -m precare revisar     ENVIO.json --base BASE.sqlite --revisor-id ID --revisor-nombre NOMBRE
                                  --matricula M --categoria {A,B,C,D} --concepto TEXTO [--fecha ISO]
    python -m precare tablero     --base BASE.sqlite --salida TABLERO.html [--ahora ISO]
    python -m precare calibrar    [especímenes] [--sin-correr] [--exe RUTA]
    python -m precare laboratorio [--casos DIR] [--salida DIR] [--sin-pdf] [--ahora ISO]

Códigos de salida: 0 si todo salió bien; 1 si algún envío se rechazó, una
revisión no procede o la campaña no coincide con los valores esperados; 2 si
la orden está mal escrita o falta una dependencia. Es un prototipo de
laboratorio: nada de lo que produce sirve para decisiones de ocupación.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from . import AVISO_LABORATORIO, VERSION_PROTOCOLO, __version__

ORDENES: tuple[str, ...] = ("formulario", "replicas", "procesar", "revisar", "tablero", "calibrar", "laboratorio")


class _Formato(argparse.RawDescriptionHelpFormatter):
    """Ayuda con el prefijo de uso en español."""

    def add_usage(self, usage, actions, groups, prefix=None):  # type: ignore[override]
        return super().add_usage(usage, actions, groups, "uso: " if prefix is None else prefix)


def _nuevo(parser_o_sub: Any, *args: Any, **kwargs: Any) -> argparse.ArgumentParser:
    """Parser (o subparser) con la ayuda y los títulos de grupo en español."""
    kwargs.setdefault("formatter_class", _Formato)
    kwargs.setdefault("add_help", False)
    p = parser_o_sub(*args, **kwargs) if isinstance(parser_o_sub, type) else parser_o_sub.add_parser(*args, **kwargs)
    p._positionals.title = "argumentos"
    p._optionals.title = "opciones"
    p.add_argument("-h", "--help", action="help", help="muestra esta ayuda y sale")
    return p


def _salida_segura() -> None:
    """Evita que un carácter que la consola no puede mostrar detenga la orden."""
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _error(mensaje: str) -> None:
    print(f"error: {mensaje}", file=sys.stderr)


def _num(x: float | None, decimales: int = 3) -> str:
    return "—" if x is None else f"{x:.{decimales}f}".replace(".", ",")


def _cuenta(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _hoy() -> str:
    from .pipeline import ZONA_HORARIA

    return datetime.now(ZONA_HORARIA).date().isoformat()


def _cargar_tablas(args: argparse.Namespace):
    from .tablas import cargar_tablas

    return cargar_tablas(args.tablas, eta_alterna=Path(args.eta_alterna) if args.eta_alterna else None)


def _niveles(pares: list[str] | None) -> dict[str, str] | None:
    if not pares:
        return None
    niveles: dict[str, str] = {}
    for par in pares:
        zona, sep, nivel = par.partition("=")
        if not sep or not zona.strip() or nivel.strip() not in ("bajo", "medio", "alto"):
            raise ValueError(f"--nivel espera ZONA=bajo|medio|alto, no {par!r}")
        niveles[zona.strip()] = nivel.strip()
    return niveles


# ---------------------------------------------------------------------------
# Órdenes
# ---------------------------------------------------------------------------


def _orden_formulario(args: argparse.Namespace) -> int:
    from . import formulario

    try:
        rutas = formulario.generar(Path(args.directorio) if args.directorio else None)
    except ImportError as exc:
        _error(str(exc))
        return 2
    print(f"XLSForm: {rutas['xlsx']}")
    print(f"XForm:   {rutas['xml'] if rutas['xml'] else 'no generado (falta pyxform)'}")
    return 0


def _orden_replicas(args: argparse.Namespace) -> int:
    from . import replicas

    fecha = args.fecha or _hoy()
    try:
        zonas = replicas.cargar_zonas(Path(args.zonas) if args.zonas else None)
        detalles = [replicas.nivel_zona(z, fecha)[1] for z in zonas.values()]
    except ValueError as exc:
        _error(str(exc))
        return 1
    if args.json:
        print(json.dumps({"aviso": AVISO_LABORATORIO, "fecha": fecha, "zonas": detalles}, ensure_ascii=False, indent=2))
        return 0
    print(AVISO_LABORATORIO)
    print(f"Nivel de réplicas por zona para una inspección el {fecha}:")
    for d in detalles:
        prob = "manual" if d["probabilidad"] is None else f"P = {_num(100.0 * d['probabilidad'], 1)} %"
        print(f"- {d['zona_id']}: {d['nivel']} ({prob}; vigencia del {d['vigencia_desde']} al {d['vigencia_hasta']})")
        print(f"  {d['explicacion']}")
    return 0


def _linea_resultado(r: dict[str, Any]) -> str:
    if r.get("existente"):
        v = r["vigente"] or {}
        revisada = " tras la revisión de segundo nivel" if v.get("revision_id") else ""
        return (
            f"{r['archivo']}: ya estaba registrado (ficha {v.get('ficha_id')}; vigente: categoría {v.get('categoria')}, "
            f"causa {v.get('causa')}, prioridad {v.get('prioridad')}, estado {v.get('estado')}{revisada}); no se "
            "recalculó ni se regeneraron documentos"
        )
    res = r["resultado"]
    r_txt = "sin R" if res.r_min is None else f"R = {_num(res.r_min, 4)} (piso {res.piso_critico}, {res.direccion_critica})"
    docs = [
        f"{t} {Path(d['pdf'] or d['tex']).name}" for t, d in (r.get("documentos") or {}).items() if d.get("tex") is not None
    ]
    return (
        f"{r['archivo']}: categoría {res.categoria}, causa {res.causa}, prioridad {res.prioridad}, estado "
        f"{res.estado}; {r_txt}, banda {res.banda}, nivel de réplicas {res.nivel_replicas}; "
        f"{len(res.alertas)} alertas; ficha {r['ids']['ficha_id']}"
        + (f"; documentos: {', '.join(docs)}" if docs else "")
    )


def _envios_de(ruta: str) -> list[tuple[str, Any, str]]:
    """(nombre, origen, nombre de carpeta) de cada envío de un archivo; divide las respuestas OData con varios envíos."""
    from . import captura

    try:
        datos = json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return [(Path(ruta).name, ruta, Path(ruta).stem)]  # el error legible lo da procesar_envio
    partes = captura.separar_envios(datos) if isinstance(datos, dict) else [datos]
    if len(partes) == 1:
        return [(Path(ruta).name, ruta, Path(ruta).stem)]
    return [(f"{Path(ruta).name}#{k}", parte, f"{Path(ruta).stem}_{k}") for k, parte in enumerate(partes, start=1)]


def _orden_procesar(args: argparse.Namespace) -> int:
    from . import pipeline, plataforma

    try:
        tablas = _cargar_tablas(args)
        niveles = _niveles(args.nivel)
        zonas, version_zonas = pipeline.zonas_de_tablas(tablas)
    except ValueError as exc:
        _error(str(exc))
        return 2
    salidas = []
    conn = plataforma.abrir(args.base)
    try:
        for ruta in args.envios:
            for nombre, origen, carpeta in _envios_de(ruta):
                ahora = args.ahora
                if args.reloj_envio:
                    try:
                        datos = origen if isinstance(origen, dict) else json.loads(Path(origen).read_text(encoding="utf-8-sig"))
                        ahora = pipeline.instante_envio(datos) or ahora
                    except (OSError, ValueError):
                        pass
                dir_docs = Path(args.docs) / carpeta if args.docs else None
                r = pipeline.procesar_envio(
                    origen, tablas, niveles, conn, dir_docs, not args.sin_pdf, ahora=ahora, zonas=zonas,
                    version_zonas=version_zonas,
                )
                r["archivo"] = nombre
                salidas.append(r)
    finally:
        conn.close()
    rechazados = [r for r in salidas if not r["aceptado"]]
    if args.json:
        datos = [
            {
                "archivo": r["archivo"],
                "aceptado": r["aceptado"],
                "errores": r["errores"],
                "fase_rechazo": r.get("fase_rechazo"),
                "resultado": r["resultado"].a_dict() if r["resultado"] is not None else None,
                "ids": r["ids"],
                "existente": r.get("existente", False),
                "vigente": r.get("vigente"),
                "tiempos_s": r["tiempos_s"],
            }
            for r in salidas
        ]
        print(json.dumps({"aviso": AVISO_LABORATORIO, "envios": datos}, ensure_ascii=False, indent=2, default=str))
    else:
        print(AVISO_LABORATORIO)
        for r in salidas:
            if r["aceptado"]:
                print(_linea_resultado(r))
            else:
                fase = {"captura": "en la captura", "replicas": "al asignar el nivel de réplicas", "plataforma": "en la plataforma"}
                donde = fase.get(r.get("fase_rechazo") or "")
                print(f"{r['archivo']}: RECHAZADO{(' ' + donde) if donde else ''} ({len(r['errores'])} errores)")
                for e in r["errores"]:
                    print(f"  - {e}")
        n_ok, n_mal = len(salidas) - len(rechazados), len(rechazados)
        print(f"Base: {args.base} ({_cuenta(n_ok, 'aceptado', 'aceptados')}, {_cuenta(n_mal, 'rechazado', 'rechazados')})")
    return 1 if rechazados else 0


def _orden_revisar(args: argparse.Namespace) -> int:
    from . import captura, pipeline, plataforma
    from .modelo import Evaluador
    from .pipeline import ZONA_HORARIA

    if not Path(args.base).is_file():
        _error(f"no existe la base {args.base}")
        return 1
    try:
        inspeccion = captura.leer_envio(args.envio)
    except captura.ErrorEnvio as exc:
        _error(str(exc))
        return 1
    conn = plataforma.abrir(args.base)
    try:
        fila = conn.execute(
            "SELECT id, resultado, version_tablas FROM ficha_decision WHERE inspeccion_id = ?", (inspeccion.id,)
        ).fetchone()
        if fila is None:
            _error(f"la inspección {inspeccion.id} no tiene ficha en {args.base}: procésela antes con «procesar»")
            return 1
        resultado = pipeline.resultado_desde_dict(json.loads(fila["resultado"]))
        if resultado.huella_entrada != inspeccion.huella():
            _error("el envío no es el que produjo la ficha registrada (la huella de la inspección no coincide)")
            return 1
        # Las tablas exactas con que se calculó la ficha, desde su versión de calibración registrada
        # (también si la tabla eta alterna ya no está en su archivo).
        tablas = pipeline.tablas_de_ficha(conn, fila["id"])
        revisor = Evaluador(
            id=args.revisor_id, nombre=args.revisor_nombre, rol=args.rol, matricula=args.matricula, entidad=args.entidad
        )
        fecha = args.fecha or datetime.now(ZONA_HORARIA).isoformat(timespec="seconds")
        r = pipeline.aplicar_revision(
            conn,
            fila["id"],
            inspeccion,
            resultado,
            revisor,
            args.categoria,
            args.concepto,
            fecha,
            tablas,
            Path(args.docs) if args.docs else None,
            not args.sin_pdf,
        )
    except ValueError as exc:  # incluye ErrorPlataforma y ErrorTablas
        _error(str(exc))
        return 1
    finally:
        conn.close()
    reg = r["registro"]
    print(AVISO_LABORATORIO)
    print(
        f"Revisión de segundo nivel de la ficha {fila['id']} ({inspeccion.id}): evaluador {reg['categoria_evaluador']}, "
        f"revisor {reg['categoria_revisor']}, final {reg['categoria_final']} (prevalece la más restrictiva); "
        f"discrepancia: {'sí' if reg['discrepancia'] else 'no'}; dentro del plazo: "
        f"{'sí' if reg['dentro_de_plazo'] else 'no'}; prioridad {r['resultado'].prioridad}; estado {r['resultado'].estado}."
    )
    for tipo, d in r["documentos"].items():
        if d.get("tex") is not None:
            print(f"  {tipo}: {d['pdf'] or d['tex']}")
    return 0


def _orden_tablero(args: argparse.Namespace) -> int:
    from . import plataforma, tablero

    if not Path(args.base).is_file():
        _error(f"no existe la base {args.base}")
        return 1
    conn = plataforma.abrir(args.base)
    try:
        ruta = tablero.generar_tablero(conn, args.salida, ahora=args.ahora)
    finally:
        conn.close()
    print(f"Tablero: {ruta}")
    return 0


def _orden_laboratorio(args: argparse.Namespace) -> int:
    from . import pipeline

    try:
        rep = pipeline.campana_laboratorio(args.casos, args.salida, compilar=not args.sin_pdf, ahora=args.ahora)
    except (FileNotFoundError, ValueError) as exc:
        _error(str(exc))
        return 1
    res = rep["resumen"]
    v = rep["verificacion"]
    print(AVISO_LABORATORIO)
    print(
        f"Campaña de laboratorio: {res['envios']} envíos ({_cuenta(res['aceptados'], 'aceptado', 'aceptados')}, "
        f"{_cuenta(res['rechazados'], 'rechazado', 'rechazados')}), "
        f"{res['edificaciones']} edificaciones, {len(rep['revisiones']['aplicadas'])} revisiones aplicadas, "
        f"{len(rep['cola_revision'])} fichas en la cola al corte."
    )
    print(
        "Categorías finales: "
        + ", ".join(f"{c} {n}" for c, n in res["por_categoria_final"].items())
        + f". Tiempo total: {_num(rep['tiempos']['campana_s'], 1)} s."
    )
    if v["casos"]["total"]:
        print(
            f"Verificación con esperados.json: casos {v['casos']['coinciden']}/{v['casos']['total']}, "
            f"revisiones {v['revisiones']['coinciden']}/{v['revisiones']['total']}."
        )
    print(f"Reporte: {Path(args.salida) / 'reporte_laboratorio.md'}")
    coinciden = v["casos"]["coinciden"] == v["casos"]["total"] and v["revisiones"]["coinciden"] == v["revisiones"]["total"]
    return 0 if coinciden and not rep["revisiones"]["errores"] else 1


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def construir_parser() -> argparse.ArgumentParser:
    from .pipeline import DIRECTORIO_CASOS, DIRECTORIO_EVIDENCIA

    p = _nuevo(
        argparse.ArgumentParser,
        prog="python -m precare",
        description=f"pre-CaRe {__version__}: prototipo de laboratorio de la herramienta CaRe.\n{AVISO_LABORATORIO}",
    )
    p.add_argument("--version", action="version", version=f"pre-CaRe {__version__} (protocolo {VERSION_PROTOCOLO})",
                   help="muestra la versión y sale")
    sub = p.add_subparsers(dest="orden", title="órdenes", metavar="ORDEN")

    s = _nuevo(sub, "formulario", help="genera el XLSForm (openpyxl) y el XForm (pyxform)",
               description="Genera care_v0lab.xlsx y, si hay pyxform, care_v0lab.xml.")
    s.add_argument("--directorio", help="directorio de salida (por defecto care/formulario)")
    s.set_defaults(funcion=_orden_formulario)

    s = _nuevo(sub, "replicas", help="nivel de réplicas de cada zona en una fecha",
               description="Nivel de réplicas por zona (Reasenberg y Jones; enjambre del Chocó con nivel manual).")
    s.add_argument("--fecha", help="fecha de la inspección, AAAA-MM-DD (por defecto, hoy)")
    s.add_argument("--zonas", help="tabla de zonas (por defecto care/tablas/v0-lab/zonas_replicas.csv)")
    s.add_argument("--json", action="store_true", help="salida en JSON")
    s.set_defaults(funcion=_orden_replicas)

    s = _nuevo(sub, "procesar", help="procesa envíos: captura, motor, plataforma y documentos",
               description="Procesa uno o varios envíos del formulario (JSON de ODK Central) de punta a punta. Una "
                           "respuesta OData con varios envíos se divide en uno por envío. Un envío ya registrado no se "
                           "recalcula ni regenera documentos.")
    s.add_argument("envios", nargs="+", metavar="ENVIO", help="archivo JSON de un envío o de una respuesta OData")
    s.add_argument("--base", required=True, help="base SQLite de la plataforma (se crea si no existe)")
    s.add_argument("--docs", help="directorio de documentos (uno por envío); sin él no se generan")
    s.add_argument("--sin-pdf", action="store_true", help="escribe los .tex sin compilarlos")
    s.add_argument("--tablas", default="v0-lab", help="versión o directorio de las tablas (por defecto v0-lab)")
    s.add_argument("--eta-alterna", help="tabla eta alterna, p. ej. tablas/derivadas/eta_falln_thesis.csv")
    s.add_argument("--nivel", action="append", metavar="ZONA=NIVEL",
                   help="nivel de réplicas fijado por el equipo (se puede repetir); sin él se calcula para la fecha")
    s.add_argument("--ahora", help="instante del cálculo, ISO 8601 (por defecto, ahora)")
    s.add_argument("--reloj-envio", action="store_true",
                   help="usa como instante del cálculo la recepción del envío en ODK Central (__system.submissionDate)")
    s.add_argument("--json", action="store_true", help="salida en JSON")
    s.set_defaults(funcion=_orden_procesar)

    s = _nuevo(sub, "revisar", help="aplica la revisión de segundo nivel a una ficha registrada",
               description="Aplica el concepto del revisor; prevalece la categoría más restrictiva.")
    s.add_argument("envio", metavar="ENVIO", help="archivo JSON del envío que produjo la ficha")
    s.add_argument("--base", required=True, help="base SQLite de la plataforma")
    s.add_argument("--revisor-id", required=True, help="identificador del revisor")
    s.add_argument("--revisor-nombre", required=True, help="nombre del revisor")
    s.add_argument("--rol", default="revisor", choices=("revisor", "ingeniero"), help="rol del revisor")
    s.add_argument("--matricula", required=True, help="matrícula profesional del revisor")
    s.add_argument("--entidad", default="", help="entidad del revisor")
    s.add_argument("--categoria", required=True, choices=("A", "B", "C", "D"), help="categoría que propone el revisor")
    s.add_argument("--concepto", required=True, help="concepto escrito del revisor")
    s.add_argument("--fecha", help="instante de la revisión, ISO 8601 (por defecto, ahora; una fecha sin hora cuenta "
                                   "hasta el final de ese día para el plazo)")
    s.add_argument("--docs", help="directorio para la ficha y el informe emitidos")
    s.add_argument("--sin-pdf", action="store_true", help="escribe los .tex sin compilarlos")
    s.set_defaults(funcion=_orden_revisar)

    s = _nuevo(sub, "tablero", help="genera el tablero territorial (HTML autocontenido)",
               description="Genera el tablero territorial desde la base de la plataforma.")
    s.add_argument("--base", required=True, help="base SQLite de la plataforma")
    s.add_argument("--salida", required=True, help="archivo HTML de salida")
    s.add_argument("--ahora", help="instante con el que se marcan las revisiones vencidas (ISO 8601)")
    s.set_defaults(funcion=_orden_tablero)

    _nuevo(sub, "calibrar", help="calibra eta de columna dúctil con el motor fall_n (ver «calibrar --help»)",
           description="Delegado en precare.calibracion; use «python -m precare calibrar --help».")

    s = _nuevo(sub, "laboratorio", help="corre la campaña de laboratorio y escribe su reporte",
               description="Campaña de laboratorio con los casos controlados y sus valores esperados.")
    s.add_argument("--casos", default=str(DIRECTORIO_CASOS), help="directorio de los casos (por defecto care/casos/laboratorio)")
    s.add_argument("--salida", default=str(DIRECTORIO_EVIDENCIA),
                   help="directorio de salida (por defecto care/evidencia/campana_v0lab)")
    s.add_argument("--sin-pdf", action="store_true", help="escribe los .tex sin compilarlos")
    s.add_argument("--ahora", help="instante de corte de la cola de revisión y del tablero (ISO 8601)")
    s.set_defaults(funcion=_orden_laboratorio)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada de ``python -m precare``."""
    argumentos = list(sys.argv[1:] if argv is None else argv)
    _salida_segura()
    if argumentos and argumentos[0] == "calibrar":
        from . import calibracion

        return calibracion.main(argumentos[1:])
    parser = construir_parser()
    args = parser.parse_args(argumentos)
    if not getattr(args, "orden", None) or not hasattr(args, "funcion"):
        parser.print_help()
        return 2
    return int(args.funcion(args))


__all__ = ["ORDENES", "construir_parser", "main"]
