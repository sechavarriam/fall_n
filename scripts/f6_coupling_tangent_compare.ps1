# CAMP-F6.10: los controles del acople de CAMP-F6.9 repetidos con dos binarios
# del tag campaigns-2026-09 que difieren solo en el factor de longitud de la
# tangente condensada (ver papers/f1-conjugate-downscaling/campaigns/
# camp-f1.7-dual-in-loop.md, prueba T2). Declarada en
# papers/f6-cultural-facilitator/campaigns/README.md antes de correr.
#   base : C:\MyLibs\fall_n-tag3\build-release\fall_n_rc_column_multiscale_f17base.exe
#   fixL : ...\fall_n_rc_column_multiscale_f17L.exe
# Argumentos: los de scripts/f6_coupling_controls.ps1 (vector ganador de
# ca_v3_s20260720), con el gancho de cada caso. Los dos binarios de un caso
# corren a la vez; los casos van uno tras otro.
param([string[]]$Only = @('early_hook', 'winner_rerun'),
      [string]$Priority = 'Idle',
      [string]$Threads = '3')
$ErrorActionPreference = 'Continue'
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$bld  = 'C:\MyLibs\fall_n-tag3\build-release'
$exes = [ordered]@{ base = "$bld\fall_n_rc_column_multiscale_f17base.exe"; fixL = "$bld\fall_n_rc_column_multiscale_f17L.exe" }
$hook = @{ early_hook = 8; winner_rerun = 106 }
$root = 'C:\MyLibs\fall_n\data\output\f6_tangent_compare'
foreach ($case in $Only) {
  $procs = @()
  foreach ($k in $exes.Keys) {
    $exe = $exes[$k]
    $out = "$root\${case}_$k"
    if (Test-Path "$out\DONE.txt") { "$case $k : ya terminada"; continue }
    New-Item -ItemType Directory -Force $out | Out-Null
    $line = "--output-dir $out --coupling two-way --homog boundary --kin-transfer faces " +
            "--local-engine snes --steps-cap 0 --force-gap-limit 0.594530 --staggered-relax 0.523395 " +
            "--max-staggered-iter 14 --coupling-start-step $($hook[$case]) --sub-bias-power 3.282274 " +
            "--sub-bias-location loaded-end --local-snes-atol 2.0"
    "$exe $line" | Out-File -Encoding utf8 "$out\invocation.txt"
    $sha = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
    "campana=CAMP-F6.10 caso=$case binario=$k exe_sha256=$sha lanzada $(Get-Date -Format s)" | Out-File -Encoding utf8 "$out\provenance.txt"
    $cmd = "set OMP_NUM_THREADS=$Threads && `"$exe`" $line 1>`"$out\run.log`" 2>`"$out\run.err.log`" & echo rc=%ERRORLEVEL% >> `"$out\provenance.txt`""
    $procs += Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', $cmd -WorkingDirectory 'C:\MyLibs\fall_n' -PassThru -WindowStyle Hidden
  }
  Start-Sleep -Seconds 3
  Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'fall_n_rc_column_multiscale_f17*' -and $_.CommandLine -like "*f6_tangent_compare\$case*" } |
    ForEach-Object { (Get-Process -Id $_.ProcessId).PriorityClass = $Priority }
  foreach ($p in $procs) { $p.WaitForExit() }
  "$case : terminado $(Get-Date -Format s)"
}
