#!/usr/bin/env bash
# CAMP-F6.7 — campana a REGLA DE CONTEO FIJA (declarada 2026-12-01 en
# papers/f6-cultural-facilitator/campaigns/README.md, antes de lanzar).
#
# Identica a scripts/f6_baselines.sh (ventana 8:56, pop 10, gen 12, d=11,
# vtarget 0.0237, wzz 0.5, caja por defecto con el piso en [-7, -3]) SALVO la
# regla de conteo: KOBATHE_CA_COUNT_ATOL=1e-6 hace que el termino n_conv/m
# cuente solo los pasos aceptados con residuo final <= 1e-6 MN. El piso de
# aceptacion sigue siendo un rasgo y sigue gobernando el solver.
#
# Exige el binario del tag campaigns-2026-09 con el parche de la variable
# (campaigns/patches/f67_count_atol.patch). Un binario sin el parche ignoraria
# la variable en silencio y correria la regla buscada.
#
# Uso: bash scripts/f6_fixedrule.sh <modelo> <semilla> <dir-salida>
#   modelo = ep | random
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$(dirname "$0")/.."

MODEL="${1:?modelo: ep|random}"
SEED="${2:?semilla}"
O="${3:?dir de salida}"
EXE="${EXE:-/c/MyLibs/fall_n-tag/build-release/fall_n_col_run20261201fr.exe}"
COUNT_ATOL="${COUNT_ATOL:-1e-6}"
THREADS=${THREADS:-3}
mkdir -p "$O/logs"

# Config LM base, identica a scripts/f6_baselines.sh.
export KOBATHE_LMNEWTON=1
export KOBATHE_LM_ATOL=1e-6
export KOBATHE_LM_MUMAXFRAC=1e-1
export KOBATHE_LM_MAXIT=120
export KOBATHE_LM_MU0=1e-2
export KOBATHE_LM_STAG=12
export KOBATHE_LM_PREDICT=1
export KOBATHE_LM_REVSUBDIV=1
export KOBATHE_LM_REVSUBN=3

base=(--analysis cyclic --amplitudes-mm 50,100,150,200 --steps-per-segment 8
  --hex-order hex27 --nx 2 --ny 2 --nz 4
  --longitudinal-bias-power 2.2 --longitudinal-bias-location fixed-end
  --top-cap-mode lateral-translation-only
  --reinforcement-mode embedded-longitudinal-bars
  --embedded-boundary-mode dirichlet-rebar-endcap
  --axial-preload-transfer-mode composite-section-force-split
  --axial-compression-mn 0.02 --axial-preload-steps 4
  --penalty-alpha-scale-over-ec 10
  --concrete-profile production-stabilized
  --concrete-characteristic-length-mode fixed-end-longitudinal-host-edge-mm
  --concrete-fracture-energy-nmm 0.14
  --kobathe-crack-softening-law damage-secant
  --kobathe-crack-eta-n 0.01 --kobathe-crack-eta-s 0.25
  --kobathe-crack-closure-transition-strain 1e-4
  --solver-policy canonical-cascade --predictor-policy secant
  --max-bisections 16 --print-progress)

{
  echo "campana=CAMP-F6.7 modelo=$MODEL semilla=$SEED exe=$EXE"
  echo "KOBATHE_CA_COUNT_ATOL=$COUNT_ATOL   (regla de conteo fija; sin la variable cuenta los aceptados)"
  echo "KOBATHE_CA=1 KOBATHE_LM_REPLAY_WINDOW=8:56 KOBATHE_CA_POP=10 KOBATHE_CA_GEN=12"
  echo "KOBATHE_CA_SEED=$SEED KOBATHE_CA_TOPFRAC=0.25 KOBATHE_CA_ASW_GENES=1"
  echo "KOBATHE_CA_VTARGET=0.0237 KOBATHE_CA_WZZ=0.5 KOBATHE_CLOSURE_STIFF_FRAC=1.0"
  echo "KOBATHE_CA_POPMODEL=$MODEL"
  echo "exe_sha=$(sha256sum "$EXE" | cut -c1-16)"
  echo "lanzada $(date -Iseconds)"
} >> "$O/invocation.txt"

KOBATHE_CLOSURE_STIFF_FRAC=1.0 \
KOBATHE_CA=1 KOBATHE_LM_REPLAY_WINDOW="8:56" \
KOBATHE_CA_POP=10 KOBATHE_CA_GEN=12 KOBATHE_CA_SEED="$SEED" \
KOBATHE_CA_TOPFRAC=0.25 KOBATHE_CA_ASW_GENES=1 \
KOBATHE_CA_VTARGET=0.0237 KOBATHE_CA_WZZ=0.5 \
KOBATHE_CA_POPMODEL="$MODEL" \
KOBATHE_CA_COUNT_ATOL="$COUNT_ATOL" \
OMP_NUM_THREADS=$THREADS "$EXE" --output-dir "$O" "${base[@]}" \
  >> "$O/logs/ca.log" 2>&1
rc=$?
echo "rc=$rc terminada $(date -Iseconds)" >> "$O/invocation.txt"
echo "[f67] $MODEL seed=$SEED rc=$rc"
exit $rc
