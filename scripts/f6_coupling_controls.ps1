# CAMP-F6.9 — controles del objetivo del acople (declarada 2026-12-01 en
# papers/f6-cultural-facilitator/campaigns/README.md). Tres corridas del driver
# acoplado con el vector ganador de ca_v3_s20260720 y solo el gancho cambiado.
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$env:OMP_NUM_THREADS = '3'
$root = 'C:\MyLibs\fall_n'
Set-Location $root
$exe = "$root\build-release\fall_n_rc_column_multiscale_run20261201.exe"
if (-not (Test-Path $exe)) { Copy-Item "$root\build-release\fall_n_rc_column_multiscale.exe" $exe }
$sha = (Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 16).ToLower()
$cases = @(@('f69_never_coupling', 250), @('f69_winner_rerun', 106), @('f69_early_hook', 8))
foreach ($c in $cases) {
  $o = "data/output/$($c[0])"
  New-Item -ItemType Directory -Force $o | Out-Null
  if (Test-Path "$o\DONE.txt") { continue }
  "campana=CAMP-F6.9 caso=$($c[0]) gancho=$($c[1]) exe=$exe exe_sha=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$o\invocation.txt"
  & $exe --output-dir $o --coupling two-way --homog boundary --kin-transfer faces `
    --local-engine snes --steps-cap 0 --force-gap-limit 0.594530 --staggered-relax 0.523395 `
    --max-staggered-iter 14 --coupling-start-step $($c[1]) --sub-bias-power 3.282274 `
    --sub-bias-location loaded-end --local-snes-atol 2.0 *> "$o\driver.log"
  $rc = $LASTEXITCODE
  "rc=$rc terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$o\invocation.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$o\DONE.txt" }
  "$($c[0]) rc=$rc"
}
