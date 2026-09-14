#!/usr/bin/env python
"""CAMP-F5.2b — rescate con continuacion robusta de los 5 casos abortados.

Mismos planos/mallas que los abortos de CAMP-F5.2, con la continuacion
bordered-fixed-control-hybrid + cascada de solver (la configuracion del
bundle nz4 vs_structural que completo con 97 subpasos).
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build-release/fall_n_reduced_rc_xfem_reference_benchmark.exe"
OUT_BASE = ROOT / "data/output/cyclic_validation"
STAMP = "20260823"
CONCURRENCY = 4
TIMEOUT_S = 5400.0

MILD = "0.0990147542977,0.0990147542977,0.990147542977"

CASES: list[tuple[str, int, float, str]] = [
    ("campf52b_M_nz3", 3, 0.6, MILD),
    ("campf52b_M_nz5", 5, 0.6, MILD),
    ("campf52b_M_nz6", 6, 0.6, MILD),
    ("campf52b_M_nz7", 7, 0.6, MILD),
    ("campf52b_P_z070", 4, 0.70, MILD),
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
        "--global-xfem-continuation", "bordered-fixed-control-hybrid",
        "--global-xfem-mixed-arc-target", "0.075",
        "--global-xfem-mixed-arc-reaction-scale-mn", "0.02",
        "--global-xfem-bordered-hybrid-disable-streak", "3",
        "--global-xfem-bordered-hybrid-retry-interval", "12",
        "--global-xfem-solver-profile", "l2",
        "--global-xfem-solver-cascade",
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
        "--xfem-crack-plane", f"20:3:0,0,{z:g}:{normal}",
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
        "tag": tag, "nz": nz, "crack_z_m": z, "returncode": rc,
        "loop_work_MN_mm": "", "peak_base_shear_MN": "",
        "peak_steel_MPa": "", "rows": 0,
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
    print(f"[campf52b] {tag} rc={rc} rows={row['rows']} "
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
    summary = OUT_BASE / f"campf52b_summary_{STAMP}.csv"
    with summary.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[campf52b] resumen: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
