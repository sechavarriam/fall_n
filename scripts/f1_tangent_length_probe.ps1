# CAMP-F1.7, sonda S1: efecto del factor de longitud de la tangente condensada
# sobre el lazo de dos vias de la columna. Declarada en
# papers/f1-conjugate-downscaling/campaigns/camp-f1.7-dual-in-loop.md antes de
# correr. Dos binarios construidos del tag campaigns-2026-09 en
# C:\MyLibs\fall_n-tag3 que difieren solo en esa linea:
#   base : fall_n_rc_column_multiscale_f17base.exe (tag)
#   fixL : fall_n_rc_column_multiscale_f17L.exe    (tag + f17_condensed_tangent_length.patch)
# Argumentos: los del caso B1 de la campana certificada
# (campaigns/launch_camp_f16_certified.ps1), con tope de pasos.
param([int]$StepsCap = 80,
      [string[]]$Only = @('base', 'fixL'),
      [string]$Priority = 'Idle',
      [string]$Tag = 'S1')
$ErrorActionPreference = 'Continue'
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$bld  = 'C:\MyLibs\fall_n-tag3\build-release'
$exes = @{ base = "$bld\fall_n_rc_column_multiscale_f17base.exe"; fixL = "$bld\fall_n_rc_column_multiscale_f17L.exe" }
$root = 'C:\MyLibs\fall_n\data\output\peer_f1\camp_f17'
$proto = 'papers\f1-conjugate-downscaling\campaigns\data\saatu6_env.txt'
$ccb = '--local-material ccb --local-gf 0.14 --local-adaptive-substeps --local-adaptive-max-substeps 200 ' +
       '--local-adaptive-max-bisections 14 --local-adaptive-growth 1.5 --local-tail-rescue-attempts 3 ' +
       '--local-tail-rescue-substep-bonus 60 --local-snes-max-it 100'
$b1 = "--coupling two-way --protocol-stride 2 $ccb --two-way-warmup 40 --max-staggered-iter 8 " +
      '--staggered-tol 0.03 --staggered-relax 0.7 --relaxation aitken'
$common = "--specimen saatu6 --protocol-csv $proto --protocol-units mm --homog boundary " +
          '--sub-nx 3 --sub-ny 3 --sub-nz 6 --force-gap-limit 0.25 ' +
          '--macro-cutback-attempts 6 --macro-backtrack-attempts 6 ' +
          '--local-snes-atol 1e-3 --local-snes-rtol 1e-6 --vtk-stride 10'
foreach ($k in $Only) {
  $exe = $exes[$k]
  $out = "$root\${Tag}_$k"
  if (Test-Path "$out\DONE.txt") { "$k : ya terminada"; continue }
  New-Item -ItemType Directory -Force $out | Out-Null
  $line = "--output-dir $out $b1 $common --steps-cap $StepsCap"
  "$exe $line" | Out-File -Encoding utf8 "$out\invocation.txt"
  $sha = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
  "campana=CAMP-F1.7 sonda=$Tag caso=$k exe_sha256=$sha lanzada $(Get-Date -Format s)" | Out-File -Encoding utf8 "$out\provenance.txt"
  $cmd = "set FALL_N_LOCAL_SOLVE_LOG=1 && `"$exe`" $line 1>`"$out\run.log`" 2>`"$out\run.err.log`" & echo rc=%ERRORLEVEL% >> `"$out\provenance.txt`""
  $p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', $cmd -WorkingDirectory 'C:\MyLibs\fall_n' -PassThru -WindowStyle Hidden
  Start-Sleep -Seconds 3
  Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'fall_n_rc_column_multiscale_f17*' -and $_.CommandLine -like "*${Tag}_$k*" } |
    ForEach-Object { (Get-Process -Id $_.ProcessId).PriorityClass = $Priority; "$k : pid $($_.ProcessId) a prioridad $Priority" }
}
