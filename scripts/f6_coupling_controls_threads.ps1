# CAMP-F6.9, adenda del 2026-12-01: el ganador con el mismo binario y la misma
# linea de comandos que f69_winner_rerun y otro numero de hilos OpenMP. Si el
# registro sale identico, el numero de hilos no explica la diferencia entre la
# corrida de julio (0.682) y la del binario del 12 de septiembre (0.525).
param([int]$Threads = 1, [string]$Name = 'f69_winner_rerun_t1')
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$env:OMP_NUM_THREADS = "$Threads"
$root = 'C:\MyLibs\fall_n'
Set-Location $root
$exe = "$root\build-release\fall_n_rc_column_multiscale_run20261201.exe"
$sha = (Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 16).ToLower()
$o = "data/output/$Name"
New-Item -ItemType Directory -Force $o | Out-Null
if (-not (Test-Path "$o\DONE.txt")) {
  "campana=CAMP-F6.9 caso=$Name gancho=106 hilos=$Threads exe=$exe exe_sha=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$o\invocation.txt"
  & $exe --output-dir $o --coupling two-way --homog boundary --kin-transfer faces `
    --local-engine snes --steps-cap 0 --force-gap-limit 0.594530 --staggered-relax 0.523395 `
    --max-staggered-iter 14 --coupling-start-step 106 --sub-bias-power 3.282274 `
    --sub-bias-location loaded-end --local-snes-atol 2.0 *> "$o\driver.log"
  $rc = $LASTEXITCODE
  "rc=$rc terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$o\invocation.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$o\DONE.txt" }
  "$Name rc=$rc"
}
$a = Get-Content "$root\data\output\f69_winner_rerun\fe2_column_hysteresis.csv"
$b = Get-Content "$root\data\output\$Name\fe2_column_hysteresis.csv"
$d = 0; for ($i = 0; $i -lt [Math]::Min($a.Count, $b.Count); $i++) { if ($a[$i] -ne $b[$i]) { $d++ } }
"filas: $($a.Count) y $($b.Count); distintas: $d"
