#!/usr/bin/env bash
# CAMP-F6.4 — lineas base de la instancia de ACOPLE FE2.
#
# Por que existe. El agnosticismo al buscador de F6 se demuestra hoy en una
# sola celda, la instancia solver, que es justamente donde la busqueda aporta
# MENOS (la ganancia sobre el mejor de los diez iniciales cae a ~3 % en d=11).
# La instancia que lleva el mejor resultado del paper, el acople FE2, tenia el
# CA cableado sin selector de modelo de poblacion. El selector se anadio el
# 2026-09-12 y se verifico en cinco celdas. Esta campana es la segunda celda.
#
# Por que es la via barata. Una campana de acople gasta pop + gen*(pop-1) =
# 6 + 6*5 = 36 evaluaciones, contra 118 de la instancia solver.
#
# MISMO BINARIO PARA LOS NUEVE BRAZOS. Los brazos EP existentes (ca_v3_s*) se
# corrieron en julio con otro binario, y el 2026-09-12 quedo medido lo que un
# cambio de binario le hace a una cuenta de esta familia (0/118 -> 21/118 con
# la misma configuracion y la misma semilla). Por eso el brazo EP se REPITE
# aqui y no se reutiliza el de julio.
#
# Uso: bash scripts/f6_fe2_baselines.sh <modelo> <semilla> <dir-salida>
#   modelo = ep | ga | random
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$(dirname "$0")/.."

MODEL="${1:?modelo: ep|ga|random}"
SEED="${2:?semilla}"
O="${3:?dir de salida}"

#  Binario del tuner y binario del driver que cada evaluacion lanza. Los dos
#  se estampan con la fecha para que una campana larga no se rompa si alguien
#  relinkea el nombre canonico mientras corre.
TUNER="${TUNER:-./build-release/fall_n_ca_fe2_tuner.exe}"
DRIVER="${DRIVER:-./build-release/fall_n_rc_column_multiscale.exe}"
VREF="${VREF:-data/output/fe2_col/macro_only/fe2_column_hysteresis.csv}"
THREADS=${THREADS:-3}

#  Configuracion del programa v3 de seis rasgos, leida de
#  data/output/ca_v3_s20260719/ca_best_traits.json y no de la prosa.
POP=6
GEN=6
STALL=3
VTARGET=0.0237
WZZ=0.5
WENV=2.0
WFID=1.0

mkdir -p "$O"
{
  echo "campana=CAMP-F6.4 modelo=$MODEL semilla=$SEED"
  echo "tuner=$TUNER"
  echo "driver=$DRIVER"
  echo "vref=$VREF"
  echo "pop=$POP gen=$GEN stall=$STALL presupuesto=$((POP + GEN * (POP - 1)))"
  echo "vtarget=$VTARGET wzz=$WZZ wenv=$WENV wfid=$WFID steps_cap=0"
  echo "tuner_sha=$(sha256sum "$TUNER" | cut -c1-16)"
  echo "driver_sha=$(sha256sum "$DRIVER" | cut -c1-16)"
  echo "lanzada $(date -Iseconds)"
} > "$O/invocation.txt"

"$TUNER" \
  --exe "$DRIVER" \
  --out "$O" \
  --vref-csv "$VREF" \
  --popmodel "$MODEL" \
  --pop "$POP" --gen "$GEN" --stall "$STALL" \
  --seed "$SEED" \
  --vtarget "$VTARGET" --wzz "$WZZ" --wenv "$WENV" --wfid "$WFID" \
  --threads "$THREADS" \
  > "$O/ca_fe2.log" 2>&1
rc=$?
echo "rc=$rc terminada $(date -Iseconds)" >> "$O/invocation.txt"
exit $rc
