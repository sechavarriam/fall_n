#!/usr/bin/env python3
"""Regenera en español la matriz de refinamiento de la rama XFEM promovida a 200 mm.

El bundle original de abril de 2026 ya no existe. Las histéresis se recuperaron
de la figura vectorial original y quedaron en
data/output/cyclic_validation/xfem_promoted_bounded_dowel_refinement_matrix_200mm_recovered_20260914
(ver PROVENANCE.txt). El panel de error usa los valores del resumen JSON de esa
corrida. La composición sigue a plot_matrix() de
run_xfem_structural_refinement_matrix.py, sin título general porque el caption de
la tesis lo cubre, y con barra de color para el tiempo de reloj que codifica el
color de los marcadores.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/output/cyclic_validation/xfem_promoted_bounded_dowel_refinement_matrix_200mm_recovered_20260914"
STEM = "xfem_promoted_bounded_dowel_refinement_matrix_200mm"
FIGURE_DIRS = [REPO / "doc/figures/validation_reboot", REPO / "PhD_Thesis/Figuras/validation_reboot"]
THESIS_DIR = REPO / "PhD_Thesis/Figuras/validacion"
CASE_COLORS = {
    "nx1_ny1_nz2_uniform": "#0f766e",
    "nx1_ny1_nz4_uniform": "#2563eb",
    "nx2_ny2_nz2_uniform": "#d97706",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    }
)


def read_curve(name: str) -> tuple[list[float], list[float]]:
    with (DATA / f"{name}_hysteresis_recovered.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [float(r["drift_mm"]) for r in rows], [float(r["base_shear_kN"]) for r in rows]


def mesh_label(summary: dict) -> str:
    return f"{summary['nx']}×{summary['ny']}×{summary['nz']}"


def main() -> int:
    summary = json.loads((DATA / "refinement_matrix_summary_apr2026.json").read_text(encoding="utf-8"))
    cases = summary["cases"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    x, y = read_curve("structural_n10_lobatto")
    axes[0].plot(x, y, color="#111827", lw=1.8, label=r"Referencia estructural, $N=10$ Lobatto")
    for case in cases:
        x, y = read_curve(case["case"])
        axes[0].plot(x, y, lw=1.0, color=CASE_COLORS[case["case"]],
                     label=f"XFEM {mesh_label(case)} uniforme")
    axes[0].set_title("Histéresis superpuestas")
    axes[0].set_xlabel("Desplazamiento en el extremo [mm]")
    axes[0].set_ylabel("Cortante basal [kN]")
    axes[0].legend(fontsize=7, loc="upper left")

    dofs = [c["solver_global_dofs"] for c in cases]
    errors = [c["peak_normalized_rms_base_shear_error"] for c in cases]
    walls = [c["wall_seconds"] for c in cases]
    norm = Normalize(vmin=min(walls), vmax=max(walls))
    scatter = axes[1].scatter(dofs, errors, c=walls, cmap="viridis", norm=norm, s=70, edgecolor="#111827", zorder=3)
    for case, d, e in zip(cases, dofs, errors):
        rightmost = d == max(dofs)
        axes[1].annotate(
            mesh_label(case),
            (d, e),
            fontsize=7,
            xytext=(-6, 5) if rightmost else (5, 4),
            textcoords="offset points",
            ha="right" if rightmost else "left",
        )
    colorbar = fig.colorbar(scatter, ax=axes[1], pad=0.02)
    colorbar.set_label("Tiempo de reloj [s]")
    colorbar.solids.set_rasterized(False)
    axes[1].set_title("Error frente a grados de libertad")
    axes[1].set_xlabel("Grados de libertad reducidos en PETSc")
    axes[1].set_ylabel("Error RMS normalizado del cortante basal")

    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(directory / f"{STEM}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    shutil.copy2(FIGURE_DIRS[0] / f"{STEM}.pdf", THESIS_DIR / f"{STEM}.pdf")
    print(f"[ok] {STEM}.pdf y .png escritos en español")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
