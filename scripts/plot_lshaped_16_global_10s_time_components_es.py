#!/usr/bin/env python3
"""Spanish redraw of the promoted 10 s roof-response comparison.

The published figure lshaped_16_promoted_elastic_inelastic_10s_time_components.pdf
(thesis copy: PhD_Thesis/Figuras/validacion/lshaped_16_global_10s_time_components.pdf)
was produced by scripts/plot_lshaped_16storey_promoted_10s_comparison.py on
2026-05-03. Two of its six input CSVs (stage_c_16storey) no longer exist, and the
current defaults of that script point to later runs. The curves were therefore
recovered from the vector PDF (see
data/output/lshaped_16_global_10s_time_components_recovered_20260914/PROVENANCE.txt)
and this script redraws them with Spanish labels, the same figure size, colors,
line widths, axis limits and layout.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

LABELS_ES = [
    "fall_n elástico promovido",
    "OpenSees ElasticTimoshenko",
    "fall_n inelástico con atajo",
    "fall_n inelástico completo",
    "OpenSees dispBeam Concrete02 sustituto",
    "OpenSees forceBeam Concrete02 Ets=0.05",
]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recovered-dir",
        default=str(root / "data/output/lshaped_16_global_10s_time_components_recovered_20260914"),
    )
    parser.add_argument("--out-dir", default=str(root / "doc/figures/validation_reboot"))
    parser.add_argument("--prefix", default="lshaped_16_promoted_elastic_inelastic_10s")
    args = parser.parse_args()

    rec = Path(args.recovered_dir)
    limits = json.loads((rec / "axes_limits.json").read_text(encoding="utf-8"))
    curves: dict[tuple[int, str], tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    with (rec / "recovered_curves_long.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["series_index"]), row["component"])
            curves[key][0].append(float(row["time_s"]))
            curves[key][1].append(float(row["value_m"]))

    plt.rcParams.update({
        "font.family": "serif",
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(3, 1, figsize=tuple(limits["figsize_in"]), sharex=True)
    for ax, comp, ylabel in zip(
        axes,
        ("ux", "uy", "uz"),
        (r"$u_x$ [m]", r"$u_y$ [m]", r"$u_z$ [m]"),
    ):
        for i, label in enumerate(LABELS_ES):
            t, v = curves[(i, comp)]
            ax.plot(t, v, linewidth=1.25, color=f"C{i}", label=label)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*limits[f"ylim_{comp}"])
    axes[-1].set_xlim(*limits["xlim"])
    axes[-1].set_xlabel("tiempo relativo en la ventana [s]")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Casos promovidos elástico/inelástico: respuesta del techo")
    fig.tight_layout()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = out_dir / f"{args.prefix}_time_components.{ext}"
        fig.savefig(path)
        print(path)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
