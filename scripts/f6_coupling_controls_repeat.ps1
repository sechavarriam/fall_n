# CAMP-F6.9, adenda del 2026-12-01: segunda repeticion del ganador con el mismo
# binario y la misma linea de comandos que f69_winner_rerun. Sirve para saber si
# la diferencia entre 0.525 (binario del 12 de septiembre) y 0.682 (corrida de
# julio) viene del binario o de una corrida que no es repetible.
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$env:OMP_NUM_THREADS = '3'
$root = 'C:\MyLibs\fall_n'
Set-Location $root
$exe = "$root\build-release\fall_n_rc_column_multiscale_run20261201.exe"
$sha = (Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 16).ToLower()
$o = 'data/output/f69_winner_rerun2'
New-Item -ItemType Directory -Force $o | Out-Null
if (-not (Test-Path "$o\DONE.txt")) {
  "campana=CAMP-F6.9 caso=f69_winner_rerun2 gancho=106 exe=$exe exe_sha=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$o\invocation.txt"
  & $exe --output-dir $o --coupling two-way --homog boundary --kin-transfer faces `
    --local-engine snes --steps-cap 0 --force-gap-limit 0.594530 --staggered-relax 0.523395 `
    --max-staggered-iter 14 --coupling-start-step 106 --sub-bias-power 3.282274 `
    --sub-bias-location loaded-end --local-snes-atol 2.0 *> "$o\driver.log"
  $rc = $LASTEXITCODE
  "rc=$rc terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$o\invocation.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$o\DONE.txt" }
  "f69_winner_rerun2 rc=$rc"
}
fc.exe /b "$root\data\output\f69_winner_rerun\fe2_column_hysteresis.csv" "$root\data\output\f69_winner_rerun2\fe2_column_hysteresis.csv" | Select-Object -First 4
