#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Plot the hysteresis of the example rc_column_cyclic.

The example writes rc_column_cyclic.csv with the columns step, drift_pct,
top_displacement_mm, base_shear_kN and converged (examples/rc_column_cyclic/README.md). This
script draws the base shear against the drift of the converged steps and saves the figure.

Usage
  py -3.12 examples/plot_hysteresis.py [CSV] [--out FIGURE]

CSV defaults to rc_column_cyclic.csv in the working directory and FIGURE to
rc_column_cyclic.png next to it; the extension of FIGURE selects the format (png, pdf, svg).
The script needs matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys


def read_curve(path: pathlib.Path) -> tuple[list[float], list[float]]:
    """Drift [%] and base shear [kN] of the converged steps of the CSV."""
    drift, shear = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["converged"] != "1":
                continue
            drift.append(float(row["drift_pct"]))
            shear.append(float(row["base_shear_kN"]))
    return drift, shear


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="?", default="rc_column_cyclic.csv")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    path = pathlib.Path(args.csv)
    if not path.is_file():
        print(f"{path} not found; run fall_n_example_rc_column_cyclic first", file=sys.stderr)
        return 1
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: python -m pip install matplotlib", file=sys.stderr)
        return 1

    drift, shear = read_curve(path)
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.plot(drift, shear, color="tab:blue", linewidth=1.2)
    ax.axhline(0.0, color="0.6", linewidth=0.6)
    ax.axvline(0.0, color="0.6", linewidth=0.6)
    ax.set_xlabel("drift [%]")
    ax.set_ylabel("base shear [kN]")
    ax.set_title("rc_column_cyclic: base shear against drift")
    ax.grid(True, linewidth=0.3)
    fig.tight_layout()
    out = pathlib.Path(args.out) if args.out else path.with_suffix(".png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out} ({len(drift)} steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
