#!/usr/bin/env bash
# CAMP-F6.5 — ensanche de la caja del piso de aceptacion.
#
# Un brazo, EP, semilla 20260719, identico a f60_ca_ep_s20260719 SALVO el
# tope del rasgo g5 = log10(piso), que sube de -3 a -1.
#
# La pregunta. §7.4 del manuscrito dice que la busqueda lleva el piso al
# borde superior de su intervalo. Un revisor contestara que eso puede ser una
# propiedad de la caja y no de la busqueda. Si el optimo verdadero esta fuera
# del intervalo, pegarse al borde es lo que hace cualquier optimizador
# competente. Ensanchando la caja la pregunta se responde con un experimento.
#
# El tope nuevo, 1e-1 MN, es cuatro veces la capacidad lateral del miembro.
# Un piso ahi acepta cualquier cosa, asi que si el optimo se pega al borde
# nuevo no queda lectura benigna.
#
# La lectura esta declarada en papers/f6-cultural-facilitator/campaigns/README.md
# ANTES de correr, y no se retoca.
#
# Uso: bash scripts/f6_widefloor.sh <dir-salida>
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$(dirname "$0")/.."

O="${1:?dir de salida}"
SEED="${SEED:-20260719}"
FLOOR_HI="${FLOOR_HI:--1.0}"
EXE="${EXE:?exportar EXE con el binario estampado}"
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
  echo "campana=CAMP-F6.5 modelo=ep semilla=$SEED exe=$EXE"
  echo "KOBATHE_CA_FLOOR_HI=$FLOOR_HI   (el default de la caja es -3.0)"
  echo "KOBATHE_CA=1 KOBATHE_LM_REPLAY_WINDOW=8:56 KOBATHE_CA_POP=10 KOBATHE_CA_GEN=12"
  echo "KOBATHE_CA_TOPFRAC=0.25 KOBATHE_CA_ASW_GENES=1"
  echo "KOBATHE_CA_VTARGET=0.0237 KOBATHE_CA_WZZ=0.5 KOBATHE_CLOSURE_STIFF_FRAC=1.0"
  echo "exe_sha=$(sha256sum "$EXE" | cut -c1-16)"
  echo "lanzada $(date -Iseconds)"
} > "$O/invocation.txt"

KOBATHE_CLOSURE_STIFF_FRAC=1.0 \
KOBATHE_CA=1 KOBATHE_LM_REPLAY_WINDOW="8:56" \
KOBATHE_CA_POP=10 KOBATHE_CA_GEN=12 KOBATHE_CA_SEED="$SEED" \
KOBATHE_CA_TOPFRAC=0.25 KOBATHE_CA_ASW_GENES=1 \
KOBATHE_CA_VTARGET=0.0237 KOBATHE_CA_WZZ=0.5 \
KOBATHE_CA_POPMODEL=ep \
KOBATHE_CA_FLOOR_HI="$FLOOR_HI" \
OMP_NUM_THREADS=$THREADS "$EXE" --output-dir "$O" "${base[@]}" \
  > "$O/logs/ca.log" 2>&1
rc=$?
echo "rc=$rc terminada $(date -Iseconds)" >> "$O/invocation.txt"
exit $rc
