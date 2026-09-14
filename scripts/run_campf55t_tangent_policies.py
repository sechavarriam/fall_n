#!/usr/bin/env python
"""CAMP-F5.5 Serie T — politicas de tangente cohesiva y de superficie en la
colocacion base, binario corregido. 4 casos."""
from __future__ import annotations

import concurrent.futures as cf
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build-release/fall_n_reduced_rc_xfem_reference_benchmark.exe"
OUT_BASE = ROOT / "data/output/cyclic_validation"
STAMP = "20260824"
CONCURRENCY = 4
TIMEOUT_S = 5400.0
MILD = "0.0990147542977,0.0990147542977,0.990147542977"

CASES = [
    dict(tag="campf55T_cohtan_activeset",
         extra=["--global-xfem-cohesive-tangent", "active-set"]),
    dict(tag="campf55T_cohtan_centralfb",
         extra=["--global-xfem-cohesive-tangent", "central-fallback"]),
    dict(tag="campf55T_surf_nanson",
         extra=["--global-xfem-cohesive-surface-tangent",
                "nanson-geometric-surface-frame"]),
    dict(tag="campf55T_surf_fd",
         extra=["--global-xfem-cohesive-surface-tangent",
                "finite-difference-surface-frame"]),
]


def build_command(c, case_dir: Path) -> list[str]:
    return [
        str(EXE),
        "--output-dir", str(case_dir),
        "--amplitudes-mm", "50,100,150,200",
        "--steps-per-segment", "4",
        "--axial-compression-mn", "0.02",
        "--global-xfem-hex-order", "hex8",
        "--global-xfem-nx", "1", "--global-xfem-ny", "1",
        "--global-xfem-nz", "4",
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
        "--xfem-crack-plane", f"20:3:0,0,0.6:{MILD}",
    ] + c["extra"]


def run_case(c) -> dict[str, object]:
    case_dir = OUT_BASE / f"{c['tag']}_{STAMP}"
    case_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(c, case_dir)
    (case_dir / "invocation.txt").write_text(
        "\n".join(cmd) + "\n", encoding="utf-8")
    log = case_dir / "orchestrator.log"
    with log.open("w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                cwd=str(ROOT), timeout=TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            rc = -999
    row: dict[str, object] = {"tag": c["tag"], "returncode": rc,
                              "loop_work_MN_mm": "", "rows": 0,
                              "iters": "", "substeps": "", "fails": ""}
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
    import json
    man = case_dir / "global_xfem_newton_manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        sc = m.get("solve_control", {})
        row["iters"] = sc.get("total_nonlinear_iterations", "")
        row["substeps"] = sc.get("total_accepted_substeps", "")
        row["fails"] = sc.get("total_failed_attempts", "")
    print(f"[campf55T] {c['tag']} rc={rc} rows={row['rows']} "
          f"LW={row['loop_work_MN_mm']} it={row['iters']}", flush=True)
    return row


def main() -> int:
    if not EXE.exists():
        return 2
    results = []
    with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futs = [pool.submit(run_case, c) for c in CASES]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    order = [c["tag"] for c in CASES]
    results.sort(key=lambda r: order.index(r["tag"]))
    summary = OUT_BASE / f"campf55T_summary_{STAMP}.csv"
    with summary.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[campf55T] resumen: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
