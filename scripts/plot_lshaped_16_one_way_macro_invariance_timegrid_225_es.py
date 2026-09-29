#!/usr/bin/env python3
"""Figura de la auditoría de invariancia macro unidireccional (ventana 1.30-2.25 s).

Reconstruye ``lshaped_16_one_way_macro_invariance_timegrid_225.pdf`` con rótulos
en español a partir de los registros en disco de

* la corrida FE2 unidireccional/XFEM de 10 s
  (``lshaped_16storey_physical_scale1_xfem_checkpoint_10s_20260510/xfem``), y
* la repetición solo global forzada sobre la grilla temporal aceptada por FE2
  (``lshaped_16storey_global_only_timegrid_225_20260511``).

El script original que dibujó la figura no quedó versionado. Este lo sustituye con
la misma lógica de muestreo que ``compare_lshaped_one_way_macro_invariance.py``:
se muestrea en los tiempos FE2 dentro de la superposición de ambas corridas y se
interpola linealmente la referencia global. No modifica el JSON de la auditoría.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_lshaped_one_way_macro_invariance import interpolate, read_table


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FE2_RUN = (
    ROOT
    / "data"
    / "output"
    / "lshaped_16storey_physical_scale1_xfem_checkpoint_10s_20260510"
    / "xfem"
)
DEFAULT_GLOBAL_RUN = ROOT / "data" / "output" / "lshaped_16storey_global_only_timegrid_225_20260511"
DEFAULT_OUTPUT_STEM = (
    ROOT / "doc" / "figures" / "validation_reboot" / "lshaped_16_one_way_macro_invariance_timegrid_225"
)

CHANNEL = "node323_dof1"
TOLERANCE_MM = 0.5
SUBPLOT_PARAMS = {
    "left": 0.1369700038580247,
    "right": 0.9791666666666666,
    "bottom": 0.07875375375375376,
    "top": 0.9031197548445723,
    "hspace": 0.10447559688150654,
}

LABELS_ES = {
    "channel": "nodo 323, uy\n[mm]",
    "fe2": "FE2 unidireccional/XFEM",
    "global": "repetición solo global",
    "roof_error": "máx |Δu_techo|\n[mm]",
    "tolerance": "0.5 mm",
    "u_inf": "||u||∞ global\n[mm]",
    "time": "t [s] en la ventana física de 10 s",
    "title": "Auditoría de invariancia macro unidireccional sobre la grilla temporal aceptada por FE2",
}


def overlap_samples(fe2_time: list[float], glob_time: list[float]) -> list[float]:
    t0 = max(min(fe2_time), min(glob_time))
    t1 = min(max(fe2_time), max(glob_time))
    return [t for t in fe2_time if t0 <= t <= t1]


def load_series(fe2_dir: Path, global_dir: Path) -> dict[str, list[float]]:
    fe2_header, fe2_rows = read_table(fe2_dir / "recorders" / "roof_displacement.csv")
    glob_header, glob_rows = read_table(global_dir / "recorders" / "roof_displacement.csv")
    fe2_cols = {name: idx for idx, name in enumerate(fe2_header)}
    glob_cols = {name: idx for idx, name in enumerate(glob_header)}
    common = [name for name in fe2_header if name != "time" and name in glob_cols]

    fe2_time = [row[fe2_cols["time"]] for row in fe2_rows]
    glob_time = [row[glob_cols["time"]] for row in glob_rows]
    times = overlap_samples(fe2_time, glob_time)

    def resample(rows, cols, time, name):
        values = [row[cols[name]] for row in rows]
        return [interpolate(time, values, t) for t in times]

    fe2_channel = resample(fe2_rows, fe2_cols, fe2_time, CHANNEL)
    glob_channel = resample(glob_rows, glob_cols, glob_time, CHANNEL)

    max_diff = [0.0] * len(times)
    for name in common:
        fe2_values = resample(fe2_rows, fe2_cols, fe2_time, name)
        glob_values = resample(glob_rows, glob_cols, glob_time, name)
        for i, (a, b) in enumerate(zip(fe2_values, glob_values)):
            max_diff[i] = max(max_diff[i], abs(a - b))

    fe2_h_header, fe2_h_rows = read_table(fe2_dir / "recorders" / "global_history.csv")
    glob_h_header, glob_h_rows = read_table(global_dir / "recorders" / "global_history.csv")
    fe2_h_cols = {name: idx for idx, name in enumerate(fe2_h_header)}
    glob_h_cols = {name: idx for idx, name in enumerate(glob_h_header)}
    fe2_h_time = [row[fe2_h_cols["time"]] for row in fe2_h_rows]
    glob_h_time = [row[glob_h_cols["time"]] for row in glob_h_rows]
    h_times = overlap_samples(fe2_h_time, glob_h_time)
    fe2_u_inf = [row[fe2_h_cols["u_inf"]] for row in fe2_h_rows]
    glob_u_inf = [row[glob_h_cols["u_inf"]] for row in glob_h_rows]

    return {
        "t": times,
        "fe2_channel_mm": [1.0e3 * v for v in fe2_channel],
        "glob_channel_mm": [1.0e3 * v for v in glob_channel],
        "max_diff_mm": [1.0e3 * v for v in max_diff],
        "t_hist": h_times,
        "fe2_u_inf_mm": [1.0e3 * interpolate(fe2_h_time, fe2_u_inf, t) for t in h_times],
        "glob_u_inf_mm": [1.0e3 * interpolate(glob_h_time, glob_u_inf, t) for t in h_times],
    }


def build_figure(series: dict[str, list[float]], labels: dict[str, str]):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True)

    ax = axes[0]
    ax.plot(series["t"], series["fe2_channel_mm"], lw=1.6, label=labels["fe2"])
    ax.plot(series["t"], series["glob_channel_mm"], "--", lw=1.2, label=labels["global"])
    ax.set_ylabel(labels["channel"])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ax.plot(series["t"], series["max_diff_mm"], color="tab:red", lw=1.5)
    ax.axhline(TOLERANCE_MM, color="k", ls=":", lw=1.0, label=labels["tolerance"])
    ax.set_ylabel(labels["roof_error"])
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    ax.plot(series["t_hist"], series["fe2_u_inf_mm"], lw=1.6, label=labels["fe2"])
    ax.plot(series["t_hist"], series["glob_u_inf_mm"], "--", lw=1.2, label=labels["global"])
    ax.set_ylabel(labels["u_inf"])
    ax.set_xlabel(labels["time"])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(labels["title"], fontsize=11)
    # Márgenes fijos: son los que produjo tight_layout(rect=(0, 0, 1, 0.97)) en la
    # figura original, de modo que la versión en español conserva la geometría exacta.
    fig.subplots_adjust(**SUBPLOT_PARAMS)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fe2-run-dir", type=Path, default=DEFAULT_FE2_RUN)
    parser.add_argument("--global-run-dir", type=Path, default=DEFAULT_GLOBAL_RUN)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--png-dpi", type=int, default=220)
    args = parser.parse_args()

    series = load_series(args.fe2_run_dir.resolve(), args.global_run_dir.resolve())
    fig = build_figure(series, LABELS_ES)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = args.output_stem.with_suffix(".pdf")
    png = args.output_stem.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=args.png_dpi)
    plt.close(fig)
    print(f"samples={len(series['t'])} max|du_roof|={max(series['max_diff_mm']):.6f} mm")
    print(pdf)
    print(png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
