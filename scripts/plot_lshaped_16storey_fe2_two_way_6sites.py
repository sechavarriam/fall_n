#!/usr/bin/env python3
"""Figuras de la campana multisitio bidireccional de seis sitios (10 s).

Produce dos laminas para el capitulo de validacion.

  * ..._6sites_observador : concordancia global con la referencia
    unidireccional y ventana de validez del acople, con el fondo coloreado por
    regimen y las compuertas de retorno superpuestas.
  * ..._6sites_sitios     : actividad local agregada de los seis dominios,
    fisuras y dano, con el mismo eje temporal.

Uso:
  python scripts/plot_lshaped_16storey_fe2_two_way_6sites.py

AVISO (2026-08-19). El reparto de crecimiento de fisuras por regimen que imprime
este script al final ("crecimiento de fisuras ... en regimen estricto") es
INCORRECTO: clasifica cada muestra de crack_evolution.csv (tiempo con 4
decimales) por el intervalo de regimen construido con la auditoria de acople
(tiempo con 6 decimales), de modo que seis pasos estrictos caen fuera de todo
intervalo y se leen como hibridos. De ahi el falso 90.4 % / 9.6 %. La cifra
correcta es 100 % / 0 %. La version corregida, que une ambos registros por
ordinal de paso (= evol_step) y verifica la union contra el reloj de la
auditoria, esta en
  papers/f2-building-multisite-fe2/plotters/plot_f2_six_site_two_way.py
Este script se conserva sin cambios de calculo solo como procedencia de las
figuras ya publicadas del capitulo.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data" / "output" / "lshaped16_kobathe_twoway_6sites_FIXED"
DEFAULT_REF = ROOT / "data" / "output" / "lshaped16_oneway_3sites_FIXED"
DEFAULT_OUT = ROOT / "doc" / "figures" / "validation_reboot"

REGIME_COLORS = {
    "strict_two_way": "#2f855a",
    "hybrid_observation_window": "#f2c94c",
}
REGIME_NAMES = {
    "strict_two_way": "bidireccional estricto",
    "hybrid_observation_window": "ventana de observación híbrida",
}
WORK_GAP_TOL = 0.30


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8", errors="ignore") as fh:
        return list(csv.DictReader(fh))


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def series(rows: list[dict[str, str]], key: str) -> list[float]:
    return [as_float(r, key) for r in rows]


def decimate(x: list[float], ys: Iterable[list[float]], max_points: int = 2600):
    ys_list = [list(y) for y in ys]
    if len(x) <= max_points:
        return x, ys_list
    stride = max(1, math.ceil(len(x) / max_points))
    return x[::stride], [y[::stride] for y in ys_list]


def node_series(rows: list[dict[str, str]], node: str) -> dict[str, list[float]]:
    return {
        "time": series(rows, "time"),
        "ux": series(rows, f"{node}_dof0"),
        "uy": series(rows, f"{node}_dof1"),
        "uz": series(rows, f"{node}_dof2"),
    }


def regime_spans(rows: list[dict[str, str]]) -> list[tuple[float, float, str]]:
    if not rows:
        return []
    spans: list[tuple[float, float, str]] = []
    start = as_float(rows[0], "time")
    last_t = start
    current = rows[0].get("coupling_regime", "")
    for row in rows[1:]:
        t = as_float(row, "time")
        regime = row.get("coupling_regime", "")
        if regime != current:
            spans.append((start, last_t, current))
            start = t
            current = regime
        last_t = t
    spans.append((start, last_t, current))
    return spans


def plot_regime_background(ax, spans, legend: bool = False) -> None:
    seen: set[str] = set()
    for start, end, regime in spans:
        color = REGIME_COLORS.get(regime)
        if not color:
            continue
        label = None
        if legend and regime not in seen:
            label = REGIME_NAMES.get(regime, regime.replace("_", " "))
        ax.axvspan(start, end, color=color, alpha=0.13, lw=0, label=label)
        seen.add(regime)


def window_stats(steps: list[dict[str, str]], width: float = 1.0):
    """Fracciones por tramo de `width` segundos: estricto y compuerta pasada."""
    if not steps:
        return [], [], []
    t0 = math.floor(min(as_float(r, "time") for r in steps))
    t1 = math.ceil(max(as_float(r, "time") for r in steps))
    centers, strict, gate = [], [], []
    a = t0
    while a < t1:
        w = [r for r in steps if a <= as_float(r, "time") < a + width]
        if w:
            centers.append(a + width / 2.0)
            strict.append(
                100.0 * sum(1 for r in w if r.get("coupling_regime") == "strict_two_way")
                / len(w)
            )
            gate.append(
                100.0 * sum(1 for r in w if r.get("return_gate_passed") == "1") / len(w)
            )
        a += width
    return centers, strict, gate


def max_abs(values: Iterable[float]) -> float:
    vals = [abs(v) for v in values]
    return max(vals) if vals else float("nan")


def save(fig, out_dir: Path, name: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=180) if ext == "png" else fig.savefig(path)
        paths.append(str(path))
    plt.close(fig)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--roof-node", default="node335")
    ap.add_argument("--prefix", default="lshaped_16_fe2_two_way_6sites")
    args = ap.parse_args()

    rec = args.run / "recorders"
    ref_rec = args.ref / "recorders"
    roof = read_rows(rec / "roof_displacement.csv")
    coupling = read_rows(rec / "fe2_two_way_coupling_audit.csv")
    cracks = read_rows(rec / "crack_evolution.csv")
    ref_roof = read_rows(ref_rec / "roof_displacement.csv")

    plt.rcParams.update({
        "font.family": "serif",
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.26,
        "grid.linewidth": 0.35,
        "legend.fontsize": 8.4,
        "axes.labelsize": 9.6,
        "axes.titlesize": 10.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
    })

    steps = [r for r in coupling if r.get("phase") == "accepted_step"]
    spans = regime_spans(steps)
    node = node_series(roof, args.roof_node)
    ref_node = node_series(ref_roof, args.roof_node)

    t_d, (ux_d, uy_d) = decimate(node["time"], [node["ux"], node["uy"]])
    tr_d, (rux_d, ruy_d) = decimate(ref_node["time"], [ref_node["ux"], ref_node["uy"]])

    t_c = series(steps, "time")
    res = series(steps, "max_force_residual_rel")
    gap = series(steps, "work_gap")
    iters = series(steps, "iterations")
    t_c_d, (res_d, gap_d, it_d) = decimate(t_c, [res, gap, iters])

    strict_times = [as_float(r, "time") for r in steps
                    if r.get("coupling_regime") == "strict_two_way"]
    t_last_strict = max(strict_times) if strict_times else float("nan")
    n_steps = len(steps)
    frac_strict = 100.0 * len(strict_times) / max(n_steps, 1)
    frac_gate = 100.0 * sum(1 for r in steps if r.get("return_gate_passed") == "1") \
        / max(n_steps, 1)

    # ── Lamina 1: el observador y su ventana de validez ──────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))

    ax = axes[0][0]
    plot_regime_background(ax, spans, legend=True)
    ax.plot(tr_d, rux_d, color="#dd6b20", lw=1.6, ls=(0, (5, 3)), alpha=0.9,
            label="referencia unidireccional, 3 sitios")
    ax.plot(t_d, ux_d, color="#2b6cb0", lw=0.85,
            label="bidireccional, 6 sitios")
    # Diferencia punto a punto sobre la malla temporal comun, en milimetros.
    diff_t, diff_v = [], []
    j = 0
    for t, u in zip(node["time"], node["ux"]):
        while j + 1 < len(ref_node["time"]) and ref_node["time"][j + 1] < t:
            j += 1
        if abs(ref_node["time"][j] - t) < 5e-3:
            diff_t.append(t)
            diff_v.append(1e3 * (u - ref_node["ux"][j]))
    dif_t_d, (dif_v_d,) = decimate(diff_t, [diff_v])
    axd = ax.twinx()
    axd.plot(dif_t_d, dif_v_d, color="#a0aec0", lw=0.5, alpha=0.7,
             label="diferencia entre ambas")
    axd.set_ylabel("diferencia [mm]", color="#718096")
    axd.tick_params(axis="y", colors="#718096")
    axd.grid(False)
    ax.set_ylabel(r"$u_x$ de techo [m]")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Concordancia global del observador")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axd.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=1, framealpha=0.92,
              fontsize=7.8)

    ax = axes[0][1]
    plot_regime_background(ax, spans)
    ax.plot(t_c_d, res_d, color="#c53030", lw=0.8, label="residuo de fuerza rel.")
    ax.plot(t_c_d, gap_d, color="#2c7a7b", lw=0.8, label="brecha de trabajo")
    ax.axhline(WORK_GAP_TOL, color="#1a202c", lw=0.8, ls=":",
               label=f"tolerancia de compuerta {WORK_GAP_TOL:.2f}")
    ax.axvline(t_last_strict, color="#2f855a", lw=0.9, ls="-.",
               label=f"último paso estricto, {t_last_strict:.3f} s")
    ax.set_ylabel("medida relativa")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Compuertas del acople")
    ax.legend(loc="upper left", framealpha=0.92)

    ax = axes[1][0]
    centers, strict_pct, gate_pct = window_stats(steps)
    width = 0.38
    ax.bar([c - width / 2 for c in centers], strict_pct, width=width,
           color="#2f855a", alpha=0.85, label="pasos en régimen estricto")
    ax.bar([c + width / 2 for c in centers], gate_pct, width=width,
           color="#dd6b20", alpha=0.85, label="pasos que pasan la compuerta")
    ax.set_ylabel("porcentaje del tramo")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Reapertura del régimen estricto, por tramos de 1 s")
    ax.legend(loc="upper right", framealpha=0.92)

    ax = axes[1][1]
    plot_regime_background(ax, spans)
    ax.plot(t_c_d, it_d, color="#553c9a", lw=0.7)
    ax.axhline(max(iters) if iters else 8, color="#1a202c", lw=0.8, ls=":",
               label=f"tope de iteraciones escalonadas, {int(max(iters))}")
    ax.set_ylabel("iteraciones escalonadas")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Presupuesto del punto fijo macro--local")
    ax.legend(loc="lower right", framealpha=0.92)

    fig.suptitle(
        f"Ko–Bathe bidireccional, seis sitios, 10 s: {n_steps} pasos, "
        f"{frac_strict:.1f} % estrictos, {frac_gate:.1f} % con compuerta",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    print("escrito:", "; ".join(save(fig, args.out, f"{args.prefix}_observador")))

    # ── Lamina 2: actividad local de los seis dominios ───────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))

    t_k = series(cracks, "time")
    total = series(cracks, "total_cracks")
    dmg = series(cracks, "max_damage_scalar")
    opening = series(cracks, "max_opening")
    t_k_d, (total_d, dmg_d, open_d) = decimate(t_k, [total, dmg, opening])

    ax = axes[0]
    plot_regime_background(ax, spans)
    ax.plot(t_k_d, total_d, color="#2b6cb0", lw=1.0)
    ax.set_ylabel("fisuras activas, seis dominios")
    ax.set_xlabel("tiempo [s]")
    ax.set_title(f"Población de fisuras, {int(total[-1])} al cierre")

    ax = axes[1]
    for i in range(6):
        ci = series(cracks, f"sub{i}_cracks")
        t_i, (ci_d,) = decimate(t_k, [ci])
        ax.plot(t_i, ci_d, lw=0.9, label=f"sitio {i}")
    ax.set_ylabel("fisuras por dominio")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Reparto entre dominios locales")
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.9)

    # El escalar de dano no esta disponible en el registro de fisuras
    # (damage_scalar_available = 0), de modo que el dano se toma del historial
    # global, que es la magnitud reportada en el resumen de la corrida.
    hist = read_rows(rec / "global_history.csv")
    t_h = series(hist, "time")
    dmg_h = series(hist, "peak_damage")
    t_h_d, (dmg_h_d,) = decimate(t_h, [dmg_h])

    ax = axes[2]
    plot_regime_background(ax, spans)
    ax.plot(t_h_d, dmg_h_d, color="#c53030", lw=1.0, label="daño pico global")
    ax2 = ax.twinx()
    ax2.plot(t_k_d, [1e3 * v for v in open_d], color="#2c7a7b", lw=0.9, ls="--",
             label="apertura máxima local")
    ax2.set_ylabel("apertura máxima [mm]")
    ax2.grid(False)
    ax.set_ylabel("daño pico global")
    ax.set_xlabel("tiempo [s]")
    ax.set_title("Daño global y apertura local")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", framealpha=0.92)

    fig.tight_layout()
    print("escrito:", "; ".join(save(fig, args.out, f"{args.prefix}_sitios")))

    # ── Cifras para el texto ─────────────────────────────────────────────────
    print("\n--- cifras de la campaña ---")
    print("pasos aceptados          %d" % n_steps)
    print("t_final                  %.4f s" % t_c[-1])
    print("regimen estricto         %.1f %% (ultimo en t = %.4f s)"
          % (frac_strict, t_last_strict))
    print("compuerta de retorno     %.1f %%" % frac_gate)
    print("iteraciones escalonadas  media %.2f, tope %d"
          % (sum(iters) / len(iters), int(max(iters))))
    hyb_gap = [as_float(r, "work_gap") for r in steps
               if r.get("coupling_regime") != "strict_two_way"]
    print("brecha de trabajo hibr.  media %.3f, max %.3f"
          % (sum(hyb_gap) / len(hyb_gap), max(hyb_gap)))
    print("fisuras al cierre        %d" % int(total[-1]))
    print("dano pico global         %.4f" % max(series(read_rows(
        rec / "global_history.csv"), "peak_damage")))
    print("apertura maxima          %.3f mm (al cierre %.3f mm)"
          % (1e3 * max(opening), 1e3 * opening[-1]))
    # Crecimiento de la poblacion de fisuras dentro y fuera del regimen
    # estricto. Los dos registros no comparten estampa temporal exacta, de modo
    # que la clasificacion se hace por el intervalo de regimen que contiene la
    # muestra, no por igualdad de tiempos.
    # BUG CONOCIDO -- NO USAR ESTA CIFRA. crack_evolution.csv imprime 4
    # decimales y la auditoria 6, y regime_spans() deja huecos entre intervalos,
    # asi que los pasos estrictos 32, 34, 60, 112, 121 y 1300 (21+3+3+24+139+82
    # = 272 fisuras) caen fuera de todo intervalo y se cuentan como hibridos:
    # sale 90.4 % / 9.6 % cuando lo correcto es 100 % / 0 %. Union correcta por
    # ordinal de paso (= evol_step) en
    # papers/f2-building-multisite-fe2/plotters/plot_f2_six_site_two_way.py
    def in_strict(t: float) -> bool:
        for start, end, regime in spans:
            if start <= t <= end:
                return regime == "strict_two_way"
        return False

    grow_strict = grow_hybrid = 0.0
    for i in range(1, len(total)):
        d = total[i] - total[i - 1]
        if d <= 0:
            continue
        if in_strict(t_k[i]):
            grow_strict += d
        else:
            grow_hybrid += d
    tot_growth = grow_strict + grow_hybrid
    if tot_growth:
        print("crecimiento de fisuras   %.1f %% en regimen estricto, %.1f %% en hibrido"
              % (100.0 * grow_strict / tot_growth, 100.0 * grow_hybrid / tot_growth))
    for comp, key in (("ux", "ux"), ("uy", "uy"), ("uz", "uz")):
        a, b = max_abs(node[key]), max_abs(ref_node[key])
        print("techo |%s| bidireccional %.4f  unidireccional %.4f  dif %.2f %%"
              % (comp, a, b, 100.0 * abs(a - b) / b))
    if diff_v:
        peak = max_abs(node["ux"])
        rms = math.sqrt(sum(v * v for v in diff_v) / len(diff_v))
        print("diferencia instantanea   max %.2f mm (%.2f %% del pico), "
              "rms %.2f mm (%.2f %% del pico), sobre %d muestras pareadas"
              % (max_abs(diff_v), 0.1 * max_abs(diff_v) / peak,
                 rms, 0.1 * rms / peak, len(diff_v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
