#!/usr/bin/env bash
# CAMP-F3.1 (paper F3): celdas remedio x fisica sobre la fisica canonica, en
# serie, con el binario reconstruido desde el tag campaigns-2026-09 (worktree
# C:/MyLibs/fall_n-tag). Manifiesto: papers/f3-branch-selection/campaigns/
# camp-f3.1-canonical-cells.md. Uso: scripts/f31_canonical_cells.sh [celdas...]
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$(dirname "$0")/.."
TAGBLD=/c/MyLibs/fall_n-tag/build-release
CANON=$TAGBLD/fall_n_reduced_rc_column_continuum_reference_benchmark.exe
STAMP=$TAGBLD/fall_n_col_run20260928tag.exe
[ -f "$STAMP" ] || cp "$CANON" "$STAMP"
SHA=$(sha256sum "$STAMP" | cut -c1-16)
export EXE="$STAMP" AMPS=50,100,150,200 SPS=8 THREADS=${THREADS:-4}

run_cell() {   # nombre  env...
  local name="$1"; shift
  local O="data/output/$name"
  mkdir -p "$O/logs"
  {
    echo "CAMP-F3.1 celda $name, lanzada $(date -Iseconds)"
    echo "exe=$STAMP sha256=$SHA (tag campaigns-2026-09, commit 05879a5fa238)"
    echo "env extra: $*"
    echo "scripts/kobathe_lmnewton_cyclic.sh $O con AMPS=$AMPS SPS=$SPS THREADS=$THREADS"
  } > "$O/invocation.txt"
  echo "[f31] $name arranca $(date +%H:%M:%S) env: $*"
  env "$@" scripts/kobathe_lmnewton_cyclic.sh "$O" > "$O/logs/launcher.log" 2>&1
  local rc=$?
  echo "rc=$rc terminada $(date -Iseconds)" >> "$O/invocation.txt"
  echo "[f31] $name fin rc=$rc $(date +%H:%M:%S): $(grep -h -o '\[lm\] DONE.*' "$O/logs/cyc.log" 2>/dev/null | tail -1)"
}

CELLS=("$@")
[ ${#CELLS[@]} -eq 0 ] && CELLS=(g0 proximal deflation_commit deflation_fallback)
for c in "${CELLS[@]}"; do
  case "$c" in
    g0)                 run_cell f31_g0_octa ;;
    proximal)           run_cell f31_proximal_octa KOBATHE_LM_LINESEARCH=1 KOBATHE_LM_PROXIMAL=0.5 ;;
    deflation_commit)   run_cell f31_deflation_commit_octa KOBATHE_LM_DEFLATE=1 ;;
    deflation_fallback) run_cell f31_deflation_fallback_octa KOBATHE_LM_DEFLATE=1 KOBATHE_LM_DEFLATE_ON_NOCONV=1 ;;
    *) echo "celda desconocida: $c" ;;
  esac
done
echo "[f31] campana terminada $(date +%H:%M:%S)"
