#!/usr/bin/env python3
"""Regenera en español y en vectorial el barrido de rotación superior a 50 mm.

La curva de referencia es la respuesta del continuo Hex8 4x4x4 (banda de
fisuración cíclica, sesgo 1.5 hacia el empotramiento y tapa superior solo
trasladada lateralmente) de abril de 2026. Su bundle ya no existe, de modo que se
recupera de las figuras vectoriales hermanas de esa misma corrida. Las curvas
estructurales vienen de corridas actuales del benchmark de columna con
\\(\\theta_y = r\\,\\Delta/L\\) y con giro superior libre, que reproducen exactamente
las de abril en r = 0, r = 0.5 y giro libre.

Antes de escribir la figura se comprueba, con la métrica del barrido original
(RMS de la diferencia de cortante basal por índice de estado, normalizado por el
mayor de los dos picos), que r = 0.5 siga siendo el mejor puente, también frente
al giro libre.
"""

from __future__ import annotations

import csv
import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "data/output/cyclic_validation/reboot_top_rotation_ratio_sweep_lateral_only_50mm_20260914"
CONTINUUM_CSV = SWEEP / "continuum_reference_recovered_from_april_pdf.csv"
CASES = [
    (0.0, SWEEP / "struct_ratio_0"),
    (0.25, SWEEP / "struct_ratio_0p25_canonical-cascade"),
    (0.5, SWEEP / "struct_ratio_0p5"),
    (1.25, SWEEP / "struct_ratio_1p25"),
]
# Giro superior sin prescribir. Su razón efectiva theta_y L / Delta queda entre
# 1.42 y 1.47, cerca del 3/2 del voladizo elástico de Euler-Bernoulli.
FREE_CASE = SWEEP / "struct_free"
STEM = "reduced_rc_top_rotation_ratio_sweep_lateral_only_50mm"
FIGURE_DIRS = [REPO / "doc/figures/validation_reboot", REPO / "PhD_Thesis/Figuras/validation_reboot"]
THESIS_DIR = REPO / "PhD_Thesis/Figuras/validacion"

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def read_continuum() -> list[tuple[float, float]]:
    with CONTINUUM_CSV.open(newline="", encoding="utf-8") as fh:
        return [(float(r["drift_mm"]), float(r["base_shear_kN"])) for r in csv.DictReader(fh)]


def read_structural(case_dir: Path) -> list[tuple[float, float]]:
    with (case_dir / "hysteresis.csv").open(newline="", encoding="utf-8") as fh:
        return [
            (1000.0 * float(r["drift_m"]), 1000.0 * float(r["base_shear_MN"]))
            for r in csv.DictReader(fh)
        ]


def metrics(reference: list[tuple[float, float]], candidate: list[tuple[float, float]]) -> tuple[float, float]:
    assert len(reference) == len(candidate), (len(reference), len(candidate))
    for (d0, _), (d1, _) in zip(reference, candidate):
        assert abs(d0 - d1) < 1.0e-2, f"estados no homólogos: {d0} frente a {d1} mm"
    errors = [c[1] - r[1] for r, c in zip(reference, candidate)]
    peak = max(max(abs(r[1]) for r in reference), max(abs(c[1]) for c in candidate), 1.0e-12)
    rms = math.sqrt(sum(e * e for e in errors) / len(errors)) / peak
    return rms, max(abs(e) for e in errors) / peak


def main() -> int:
    continuum = read_continuum()
    cases = [(ratio, read_structural(path)) for ratio, path in CASES]
    free = read_structural(FREE_CASE)
    ranking = []
    for ratio, rows in cases:
        rms, mx = metrics(continuum, rows)
        ranking.append((rms, ratio))
        print(f"r={ratio:<5g} RMS normalizado={rms:.4f} máximo normalizado={mx:.4f}")
    rms_free, mx_free = metrics(continuum, free)
    print(f"libre RMS normalizado={rms_free:.4f} máximo normalizado={mx_free:.4f}")
    best_rms, best_ratio = min(ranking)
    if abs(best_ratio - 0.5) > 1.0e-12 or rms_free <= best_rms:
        print(f"ATENCIÓN: el mejor puente no es r=0.5. No se escribe la figura.")
        return 2

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([d for d, _ in continuum], [v for _, v in continuum], color="black", linewidth=2.0,
            label="referencia continua Hex8")
    colors = plt.cm.viridis([i / (len(cases) - 1) for i in range(len(cases))])
    for color, (ratio, rows) in zip(colors, cases):
        ax.plot([d for d, _ in rows], [v for _, v in rows], color=color, linewidth=1.3, linestyle="--",
                label=rf"estructural, $r={ratio:g}$")
    ax.plot([d for d, _ in free], [v for _, v in free], color="0.45", linewidth=1.3, linestyle=":",
            label="estructural, giro libre")
    ax.set_xlabel(r"Desplazamiento en el extremo $\Delta$ [mm]")
    ax.set_ylabel("Cortante basal [kN]")
    ax.legend(fontsize=8.5, title_fontsize=8.5, loc="upper right", title=r"$\theta_y=r\,\Delta/L$")
    fig.tight_layout()
    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(directory / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)
    shutil.copy2(FIGURE_DIRS[0] / f"{STEM}.pdf", THESIS_DIR / f"{STEM}.pdf")
    print(f"[ok] {STEM}.pdf y .png escritos; mejor puente r={best_ratio:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
