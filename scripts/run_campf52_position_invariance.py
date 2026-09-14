#!/usr/bin/env python
"""CAMP-F5.2 — invariancia de posicion del cruce dentro del elemento.

Corre la matriz definida en
papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.2-position-invariance.md
sobre el binario build-release actual, con concurrencia acotada y manifiesto
argv por corrida (invocation.txt).
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build-release/fall_n_reduced_rc_xfem_reference_benchmark.exe"
OUT_BASE = ROOT / "data/output/cyclic_validation"
STAMP = "20260823"
CONCURRENCY = 4
TIMEOUT_S = 3600.0

MILD = "0.0990147542977,0.0990147542977,0.990147542977"
STRONG = "0.226107815823,0.361772505317,0.904431263292"
HORIZ = "0,0,1"


def plane(z: float, normal: str) -> str:
    return f"20:3:0,0,{z:g}:{normal}"


CASES: list[tuple[str, int, float, str]] = [
    # (tag, nz, crack_z, normal)
    ("campf52_M_nz3", 3, 0.6, MILD),
    ("campf52_M_nz4", 4, 0.6, MILD),
    ("campf52_M_nz5", 5, 0.6, MILD),
    ("campf52_M_nz6", 6, 0.6, MILD),
    ("campf52_M_nz7", 7, 0.6, MILD),
    ("campf52_P_z050", 4, 0.50, MILD),
    ("campf52_P_z055", 4, 0.55, MILD),
    ("campf52_P_z065", 4, 0.65, MILD),
    ("campf52_P_z070", 4, 0.70, MILD),
    ("campf52_O_horiz", 4, 0.6, HORIZ),
    ("campf52_O_strong", 4, 0.6, STRONG),
]


def build_command(case_dir: Path, nz: int, z: float, normal: str) -> list[str]:
    return [
        str(EXE),
        "--output-dir", str(case_dir),
        "--amplitudes-mm", "50,100,150,200",
        "--steps-per-segment", "4",
        "--axial-compression-mn", "0.02",
        "--global-xfem-hex-order", "hex8",
        "--global-xfem-nx", "1",
        "--global-xfem-ny", "1",
        "--global-xfem-nz", str(nz),
        "--global-xfem-bias-power", "1",
        "--global-xfem-bias-location", "fixed-end",
        "--global-xfem-kinematic-formulation", "corotational",
        "--global-xfem-concrete-material", "cyclic-crack-band",
        "--global-xfem-shear-cap-mpa", "0.02",
        "--global-xfem-continuation", "mixed-arc-length",
        "--global-xfem-mixed-arc-target", "0.5",
        "--global-xfem-solver-profile", "l2",
        "--global-xfem-adaptive-increments",
        "--global-xfem-max-bisections", "12",
        "--global-xfem-solver-max-iterations", "120",
        "--global-xfem-crack-crossing-rebar-area-scale", "1",
        "--global-xfem-crack-crossing-rebar-mode", "dowel-x",
        "--global-xfem-crack-crossing-bridge-law", "bounded-slip",
        "--global-xfem-crack-crossing-axis-frame", "corotational-host",
        "--global-xfem-crack-crossing-host-axis-tangent", "finite-difference",
        "--global-xfem-crack-crossing-yield-force-mn", "0.0019",
        "--global-xfem-crack-crossing-force-cap-mn", "0.0019",
        "--xfem-crack-plane", plane(z, normal),
    ]


def run_case(tag: str, nz: int, z: float, normal: str) -> dict[str, object]:
    case_dir = OUT_BASE / f"{tag}_{STAMP}"
    case_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(case_dir, nz, z, normal)
    (case_dir / "invocation.txt").write_text(
        "\n".join(cmd) + "\n", encoding="utf-8")
    log = case_dir / "orchestrator.log"
    with log.open("w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.STDOUT,
                cwd=str(ROOT), timeout=TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            rc = -999
    row: dict[str, object] = {
        "tag": tag, "nz": nz, "crack_z_m": z, "normal": normal,
        "returncode": rc, "loop_work_MN_mm": "", "peak_base_shear_MN": "",
        "peak_steel_MPa": "", "substeps": "", "rows": 0,
    }
    hyst = case_dir / "global_xfem_newton_hysteresis.csv"
    if hyst.exists():
        with hyst.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        row["rows"] = len(rows)
        if len(rows) > 5:
            u = [float(r["drift_mm"]) for r in rows]
            f = [float(r["base_shear_MN"]) for r in rows]
            lw = sum((u[i + 1] - u[i]) * 0.5 * (f[i + 1] + f[i])
                     for i in range(len(u) - 1))
            row["loop_work_MN_mm"] = f"{lw:.6g}"
            row["peak_base_shear_MN"] = f"{max(abs(x) for x in f):.6g}"
            row["peak_steel_MPa"] = (
                f"{max(abs(float(r['max_abs_steel_stress_MPa'])) for r in rows):.4g}")
            row["substeps"] = rows[-1].get("accepted_substeps", "")
    print(f"[campf52] {tag} rc={rc} rows={row['rows']} "
          f"LW={row['loop_work_MN_mm']}", flush=True)
    return row


def main() -> int:
    if not EXE.exists():
        print(f"exe no encontrado: {EXE}", file=sys.stderr)
        return 2
    results: list[dict[str, object]] = []
    with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futs = [pool.submit(run_case, *case) for case in CASES]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: [c[0] for c in CASES].index(r["tag"]))
    summary = OUT_BASE / f"campf52_summary_{STAMP}.csv"
    with summary.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[campf52] resumen: {summary}", flush=True)
    bad = [r for r in results if r["returncode"] != 0]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
