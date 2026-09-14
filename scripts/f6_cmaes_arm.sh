#!/usr/bin/env bash
# CAMP-F6.6 — brazo CMA-ES contra el CA de ca5_asw, sobre el MISMO arnes de
# replica de ventana, el MISMO objetivo, la MISMA caja de 11 dimensiones, la
# MISMA muestra inicial derivada de la semilla y el MISMO presupuesto de 118
# evaluaciones (10 iniciales + 12 x 9 por la ranura elitista).
#
# A diferencia de ep / ga / random, este brazo NO es una politica de poblacion
# dentro de CulturalAlgorithm::maximize: tiene su propio lazo
# (src/algorithms/optimization/CmaEsOptimizer.hh). Es el unico brazo de la
# campana que pone a prueba el agnosticismo al buscador contra un flujo de
# control distinto y no contra otra politica del mismo lazo.
#
# Ajustes del CMA-ES: lambda = pop - 1 = 9, mu = 4, pesos logaritmicos,
# sigma0 = 0.3 del lado de la caja NORMALIZADA (el default de la literatura,
# deliberadamente SIN afinar sobre este problema).
#
# NO LANZA NADA POR SI SOLO salvo que se le pase --go: el coste es de unas 21
# horas de pared por semilla.
#
# Uso:
#   bash scripts/f6_cmaes_arm.sh              # imprime el plan y el coste
#   bash scripts/f6_cmaes_arm.sh --go         # las tres semillas EN SECUENCIA
#   PAR=1 bash scripts/f6_cmaes_arm.sh --go   # las tres EN PARALELO (9 hilos)
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-20260719 20260720 20260721}"
STAMP="${STAMP:-$(date +%Y%m%d)f8}"
EXE="./build-release/fall_n_col_run${STAMP}.exe"
OUTROOT="${OUTROOT:-data/output}"
THREADS="${THREADS:-3}"
PAR="${PAR:-0}"
MIN_PER_EVAL="${MIN_PER_EVAL:-10.9}"   # media de las corridas fiables de F6

plan() {
  echo "brazo      : cmaes (CMA-ES, lazo propio)"
  echo "semillas   : $SEEDS"
  echo "binario    : $EXE (copia estampada; el canonico queda libre)"
  echo "salidas    : $OUTROOT/f66_cmaes_s<semilla>"
  echo "presupuesto: 118 evaluaciones por semilla (pop 10, gen 12)"
  echo "hilos      : $THREADS por brazo; PAR=$PAR"
  python - "$MIN_PER_EVAL" <<'PY'
import sys
v = float(sys.argv[1])
h = 118 * v / 60.0
print("coste      : %.1f min/evaluacion -> %.1f h por semilla" % (v, h))
print("             %.1f h en secuencia (%.1f dias) / %.1f h en paralelo"
      % (3 * h, 3 * h / 24.0, h))
PY
}

plan
if [ "${1:-}" != "--go" ]; then
  echo
  echo "en seco. Anade --go para lanzar de verdad."
  exit 0
fi

# Copia estampada: si hay una campana corriendo desde el nombre canonico, el
# enlazado no la toca y la corrida larga arranca desde su propia copia.
ninja -C build-release fall_n_reduced_rc_column_continuum_reference_benchmark
cp build-release/fall_n_reduced_rc_column_continuum_reference_benchmark.exe "$EXE"
echo "[f6.6] binario estampado en $EXE"

pids=""
for s in $SEEDS; do
  O="$OUTROOT/f66_cmaes_s$s"
  mkdir -p "$O"
  echo "[f6.6] semilla $s -> $O  $(date -Iseconds)"
  if [ "$PAR" = "1" ]; then
    EXE="$EXE" THREADS="$THREADS" bash scripts/f6_baselines.sh cmaes "$s" "$O" &
    pids="$pids $!"
  else
    EXE="$EXE" THREADS="$THREADS" bash scripts/f6_baselines.sh cmaes "$s" "$O"
  fi
done
[ -n "$pids" ] && wait $pids

echo "[f6.6] serie completa $(date -Iseconds)"
for s in $SEEDS; do
  O="$OUTROOT/f66_cmaes_s$s"
  echo "  semilla $s: $(grep -c '^\[ca\] eval=' "$O/logs/ca.log" 2>/dev/null) evaluaciones, $(tail -1 "$O/ca_history.csv" 2>/dev/null | cut -d, -f2) mejor"
done
