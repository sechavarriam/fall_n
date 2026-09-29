#!/usr/bin/env python3
"""Regenera en español las dos figuras del puente continuo Hex8 6x6x12 (200 mm).

El bundle de la corrida original (``reboot_structural_continuum_damage_proxy_cyclic_200mm_6x6x12_hex8_bias2*``)
ya no existe en ``data/output``. Las figuras publicadas son vectoriales, de modo
que las curvas se recuperan del propio PDF. La escala se calibra contra las
líneas de grilla y los límites contra el recuadro de los ejes. El script NO
ejecuta ningún solver y verifica que las curvas regeneradas coincidan con las
originales.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import fitz
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DOC_DIR = REPO / "doc/figures/validation_reboot"
THESIS_DIR = REPO / "PhD_Thesis/Figuras/validacion"
THESIS_FALLBACK_DIR = REPO / "PhD_Thesis/Figuras/validation_reboot"
SUFFIX = "corotational_tensile_crack_band_damage_proxy_et0p1_6x6x12_bias2_200mm"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
        "figure.dpi": 140,
        "savefig.dpi": 300,
    }
)
BLUE = "#0b5fa5"
GREY = "#444444"

FIGURES = [
    {
        "stem": f"reduced_rc_structural_continuum_hysteresis_overlay_{SUFFIX}",
        "xticks": [-200, -150, -100, -50, 0, 50, 100, 150, 200],
        "yticks": [-30, -20, -10, 0, 10, 20, 30],
        "title": "Histéresis estructural y continua de la columna reducida",
        "xlabel": "Desplazamiento en el extremo [mm]",
        "ylabel": "Cortante basal [kN]",
        "series": [
            {"width": 1.6, "color": BLUE, "linestyle": "-", "label": "Timoshenko estructural"},
            {"width": 1.3, "color": GREY, "linestyle": "--", "label": "Continuo Hex8"},
        ],
    },
    {
        "stem": f"reduced_rc_structural_continuum_steel_hysteresis_overlay_{SUFFIX}",
        "xticks": [0.00, 0.02, 0.04, 0.06, 0.08],
        "yticks": [-400, -200, 0, 200, 400, 600],
        "title": "Lazo del acero en la fibra estructural orientada y la barra embebida",
        "xlabel": r"Deformación del acero $\varepsilon$",
        "ylabel": r"Esfuerzo del acero $\sigma$ [MPa]",
        "series": [
            {"width": 1.6, "color": BLUE, "linestyle": "-",
             "label": "Fibra estructural de acero (orientada según Hex8)"},
            {"width": 1.3, "color": BLUE, "linestyle": "--",
             "label": "Barra de acero embebida en el continuo Hex8"},
        ],
    },
]


def is_grey(color) -> bool:
    return color is not None and all(abs(c - 0.69) < 0.01 for c in color)


def extract(pdf_path: Path, spec: dict) -> dict:
    """Recupera curvas en unidades de datos y los límites de los ejes."""
    page = fitz.open(pdf_path)[0]
    drawings = page.get_drawings()
    vgrid, hgrid = [], []
    for d in drawings:
        if is_grey(d.get("color")) and len(d["items"]) == 1 and d["items"][0][0] == "l":
            p, q = d["items"][0][1], d["items"][0][2]
            if abs(p.x - q.x) < 1e-6:
                vgrid.append(p.x)
            elif abs(p.y - q.y) < 1e-6:
                hgrid.append(p.y)
    vgrid.sort()
    hgrid.sort(reverse=True)  # PDF con origen arriba: la grilla inferior va primero
    assert len(vgrid) == len(spec["xticks"]), f"grilla vertical {len(vgrid)} != {len(spec['xticks'])}"
    assert len(hgrid) == len(spec["yticks"]), f"grilla horizontal {len(hgrid)} != {len(spec['yticks'])}"
    ax_, bx_ = np.polyfit(vgrid, spec["xticks"], 1)
    ay_, by_ = np.polyfit(hgrid, spec["yticks"], 1)
    resx = np.max(np.abs(np.polyval([ax_, bx_], vgrid) - spec["xticks"]))
    resy = np.max(np.abs(np.polyval([ay_, by_], hgrid) - spec["yticks"]))
    span_x = spec["xticks"][-1] - spec["xticks"][0]
    span_y = spec["yticks"][-1] - spec["yticks"][0]
    assert resx < 1e-4 * span_x and resy < 1e-4 * span_y, f"calibración no lineal {resx}, {resy}"

    fx = lambda x: ax_ * x + bx_
    fy = lambda y: ay_ * y + by_

    # Recuadro de ejes: el rectángulo blanco que no ocupa toda la página.
    page_area = page.rect.width * page.rect.height
    boxes = [d["rect"] for d in drawings
             if d.get("fill") == (1.0, 1.0, 1.0) and d["rect"].width * d["rect"].height < 0.95 * page_area]
    assert len(boxes) == 1, f"recuadros de ejes {len(boxes)}"
    box = boxes[0]
    xlim = (fx(box.x0), fx(box.x1))
    ylim = (fy(box.y1), fy(box.y0))

    curves = []
    for s in spec["series"]:
        cands = [d for d in drawings
                 if d.get("color") is not None and not is_grey(d.get("color"))
                 and d.get("width") is not None and abs(d["width"] - s["width"]) < 0.05
                 and len(d["items"]) >= 10]
        assert len(cands) == 1, f"serie de ancho {s['width']}: {len(cands)} candidatas"
        items = cands[0]["items"]
        assert all(it[0] == "l" for it in items)
        pts = [items[0][1]]
        for prev, it in zip(items[:-1], items[1:]):
            assert abs(prev[2].x - it[1].x) < 1e-6 and abs(prev[2].y - it[1].y) < 1e-6, "trazo discontinuo"
        pts += [it[2] for it in items]
        curves.append((np.array([fx(p.x) for p in pts]), np.array([fy(p.y) for p in pts])))
    return {"curves": curves, "xlim": xlim, "ylim": ylim, "span": (span_x, span_y)}


def render(spec: dict, data: dict, out_stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    for s, (x, y) in zip(spec["series"], data["curves"]):
        ax.plot(x, y, color=s["color"], linewidth=s["width"], linestyle=s["linestyle"], label=s["label"])
    ax.set_xlim(*data["xlim"])
    ax.set_ylim(*data["ylim"])
    ax.set_xticks(spec["xticks"])
    ax.set_yticks(spec["yticks"])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    ax.set_title(spec["title"])
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"))
    plt.close(fig)


def main() -> int:
    extracted = [(spec, extract(DOC_DIR / f"{spec['stem']}.pdf", spec)) for spec in FIGURES]
    for spec, data in extracted:
        out_stem = DOC_DIR / spec["stem"]
        render(spec, data, out_stem)
        shutil.copy2(out_stem.with_suffix(".pdf"), THESIS_DIR / f"{spec['stem']}.pdf")
        for ext in ("pdf", "png"):
            shutil.copy2(out_stem.with_suffix(f".{ext}"), THESIS_FALLBACK_DIR / f"{spec['stem']}.{ext}")
        check = extract(out_stem.with_suffix(".pdf"), spec)
        span_x, span_y = data["span"]
        worst = 0.0
        for (x0, y0), (x1, y1) in zip(data["curves"], check["curves"]):
            assert len(x0) == len(x1), f"puntos {len(x0)} != {len(x1)}"
            worst = max(worst, np.max(np.abs(x0 - x1)) / span_x, np.max(np.abs(y0 - y1)) / span_y)
        assert worst < 1e-4, f"{spec['stem']}: desviación relativa {worst:.2e}"
        npts = [len(x) for x, _ in data["curves"]]
        print(f"[ok] {spec['stem'][:60]}... puntos={npts} desviación relativa máx={worst:.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
