#!/usr/bin/env python
"""CAMP-F5.5 — matriz de benchmark en el binario corregido (2026-08-24).

Series R (regeneracion CAMP-F5.2), K (cinematica), H (orden de elemento),
M2 (refinamiento en planta). Diseño declarado en
papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.5-corrected-benchmark.md.
Concurrencia acotada, invocation.txt por corrida, resumen CSV.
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
STAMP = "20260824"
CONCURRENCY = 4
TIMEOUT_S = 7200.0

MILD = "0.0990147542977,0.0990147542977,0.990147542977"
STRONG = "0.226107815823,0.361772505317,0.904431263292"
HORIZ = "0,0,1"


def case(tag, *, nx=1, ny=1, nz=4, z=0.6, normal=MILD, hex_order="hex8",
         kinematics="corotational", continuation="mixed-arc-length",
         allow_guarded=False):
    return {
        "tag": tag, "nx": nx, "ny": ny, "nz": nz, "z": z,
        "normal": normal, "hex_order": hex_order,
        "kinematics": kinematics, "continuation": continuation,
        "allow_guarded": allow_guarded,
    }


CASES = [
    # Serie R — regeneracion de CAMP-F5.2
    case("campf55_R_nz3", nz=3),
    case("campf55_R_nz4", nz=4),
    case("campf55_R_nz5", nz=5),
    case("campf55_R_nz6", nz=6),
    case("campf55_R_nz7", nz=7),
    case("campf55_R_z050", z=0.50),
    case("campf55_R_z055", z=0.55),
    case("campf55_R_z065", z=0.65),
    case("campf55_R_z070", z=0.70),
    case("campf55_R_horiz", normal=HORIZ),
    case("campf55_R_strong", normal=STRONG),
    # Serie K — cinematica
    case("campf55_K_smallstrain", kinematics="small-strain"),
    case("campf55_K_totallag", kinematics="total-lagrangian",
         allow_guarded=True),
    case("campf55_K_updatedlag", kinematics="updated-lagrangian",
         allow_guarded=True),
    # Serie H — orden de elemento
    case("campf55_H_hex20", hex_order="hex20"),
    case("campf55_H_hex27", hex_order="hex27"),
    # Serie M2 — refinamiento en planta
    case("campf55_M2_224", nx=2, ny=2, nz=4),
    case("campf55_M2_336", nx=3, ny=3, nz=6),
]


def build_command(c, case_dir: Path) -> list[str]:
    cmd = [
        str(EXE),
        "--output-dir", str(case_dir),
        "--amplitudes-mm", "50,100,150,200",
        "--steps-per-segment", "4",
        "--axial-compression-mn", "0.02",
        "--global-xfem-hex-order", c["hex_order"],
        "--global-xfem-nx", str(c["nx"]),
        "--global-xfem-ny", str(c["ny"]),
        "--global-xfem-nz", str(c["nz"]),
        "--global-xfem-bias-power", "1",
        "--global-xfem-bias-location", "fixed-end",
        "--global-xfem-kinematic-formulation", c["kinematics"],
        "--global-xfem-concrete-material", "cyclic-crack-band",
        "--global-xfem-shear-cap-mpa", "0.02",
        "--global-xfem-continuation", c["continuation"],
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
        "--xfem-crack-plane", f"20:3:0,0,{c['z']:g}:{c['normal']}",
    ]
    if c["allow_guarded"]:
        cmd.append("--allow-guarded-xfem-finite-kinematics")
    if c["continuation"] == "bordered-fixed-control-hybrid":
        cmd += ["--global-xfem-mixed-arc-reaction-scale-mn", "0.02",
                "--global-xfem-bordered-hybrid-disable-streak", "3",
                "--global-xfem-bordered-hybrid-retry-interval", "12",
                "--global-xfem-solver-cascade"]
    return cmd


def run_case(c) -> dict[str, object]:
    case_dir = OUT_BASE / f"{c['tag']}_{STAMP}"
    case_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(c, case_dir)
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
        "tag": c["tag"], "hex": c["hex_order"], "kin": c["kinematics"],
        "mesh": f"{c['nx']}x{c['ny']}x{c['nz']}", "z": c["z"],
        "normal": c["normal"][:14], "returncode": rc,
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
    print(f"[campf55] {c['tag']} rc={rc} rows={row['rows']} "
          f"LW={row['loop_work_MN_mm']}", flush=True)
    return row


def main() -> int:
    if not EXE.exists():
        print(f"exe no encontrado: {EXE}", file=sys.stderr)
        return 2
    results: list[dict[str, object]] = []
    with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futs = [pool.submit(run_case, c) for c in CASES]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    order = [c["tag"] for c in CASES]
    results.sort(key=lambda r: order.index(r["tag"]))
    summary = OUT_BASE / f"campf55_summary_{STAMP}.csv"
    with summary.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[campf55] resumen: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
