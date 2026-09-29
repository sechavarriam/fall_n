#!/usr/bin/env python3
"""Spanish version of the fixed vs adaptive local transition-policy figure.

The recorder CSVs behind ``compare_fe2_local_transition_policy.py`` (16-storey
L-shaped FE2 campaign, fixed run ``lshaped_multiscale_16`` and adaptive run
``lshaped_multiscale_16_adaptive_transition_v3``) are no longer on disk.  The
curves were recovered from the published vector PDF by
``data/output/lshaped_16_fe2_transition_policy_recovered_20260914/recover_from_pdf.py``.
This script redraws the same three panels with Spanish labels, reusing the
recovered axes rectangles, limits and tick values so that data, numbers,
colours, layout and figure size are unchanged.

Output: doc/figures/validation_reboot/lshaped_16_fe2_transition_policy_live_comparison.{pdf,png}
(copied to the thesis as Figuras/validacion/lshaped_16_fe2_transition_policy.pdf
by scripts/sync_thesis_figures_9b.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data/output/lshaped_16_fe2_transition_policy_recovered_20260914"
OUTPUT_PREFIX = (
    REPO / "doc/figures/validation_reboot/lshaped_16_fe2_transition_policy_live_comparison"
)

POLICY_LABEL = {
    "fixed": "política fija",
    "adaptive": "política adaptativa",
}
Y_LABEL = {
    "local_solve_seconds": "tiempo de resolución local [s]",
    "max_force_residual": "residuo máximo de fuerza",
    "max_tangent_column_residual": "residuo máximo de columna tangente",
}
X_LABEL = "tiempo [s]"


def read_series(path: Path) -> tuple[list[float], list[float]]:
    times: list[float] = []
    values: list[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader)  # vertex, time_s, <column>
        for _, t, v in reader:
            if t == "":
                times.append(math.nan)
                values.append(math.nan)
            else:
                times.append(float(t))
                values.append(float(v))
    return times, values


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--output-prefix", type=Path, default=OUTPUT_PREFIX)
    args = ap.parse_args()

    calib = json.loads((args.data_dir / "axes_calibration.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=tuple(calib["figsize_in"]))

    axes = []
    for panel in calib["panels"]:
        ax = fig.add_axes(panel["axes_rect_figure_fraction"], sharex=axes[0] if axes else None)
        # Same plotting order as the original: fixed (C0) first, adaptive (C1) second.
        for policy in ("fixed", "adaptive"):
            t, v = read_series(args.data_dir / panel["series"][policy]["csv"])
            ax.plot(t, v, label=POLICY_LABEL[policy])
        if panel["scale"] == "symlog":
            ax.set_yscale("symlog", linthresh=1.0e-6)
            ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(*panel["xlim"])
        ax.set_ylim(*panel["ylim"])
        ax.set_xticks(panel["x_ticks"])
        ax.set_yticks(panel["y_ticks"])
        ax.set_ylabel(Y_LABEL[panel["name"]])
        ax.grid(True, alpha=0.25)
        axes.append(ax)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel(X_LABEL)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".pdf"))
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(args.output_prefix.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
