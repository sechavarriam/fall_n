# CAMP-F5.8, medida en el driver de la referencia. Repite el caso n10_lobatto de
# la matriz de Timoshenko (argumentos de
# scripts/run_reduced_rc_timoshenko_matrix_experiment.py) con el binario del
# arbol limpio del tag que lleva el parche f58d, que anade
# hysteresis_converged.csv con el cortante tomado antes de confirmar el paso.
# Declarada en papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.8-ablations.md
# antes de correr.
#   ref  : --steps-per-segment 2 (49 filas, la corrida archivada de mayo)
#   ref6 : --steps-per-segment 6 (145 filas)
param([string]$Stamp = '20261202',
      [string]$Exe = 'C:\MyLibs\fall_n-tag2\build-release\fall_n_reduced_rc_column_reference_benchmark.exe',
      [string]$Prefix = 'campf58d',
      [string[]]$Only = @())
$ErrorActionPreference = 'Continue'
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = 'C:\MyLibs\fall_n\data\output\cyclic_validation'
$sha  = (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower()
$cases = @(
  @{ name = 'ref';  steps = '2' },
  @{ name = 'ref6'; steps = '6' },
  # Lectura anadida sobre el muestreo (289 y 577 filas).
  @{ name = 'ref12'; steps = '12' },
  @{ name = 'ref24'; steps = '24' },
  # Enmienda: ref12 y ref24 abortan; muestreos intermedios.
  @{ name = 'ref3'; steps = '3' },
  @{ name = 'ref4'; steps = '4' },
  @{ name = 'ref8'; steps = '8' }
)
foreach ($c in $cases) {
  if ($Only.Count -gt 0 -and $Only -notcontains $c.name) { continue }
  $out = "$root\${Prefix}_$($c.name)_$Stamp"
  if (Test-Path "$out\DONE.txt") { "$($c.name): ya terminada"; continue }
  New-Item -ItemType Directory -Force $out | Out-Null
  $argv = @('--analysis', 'cyclic', '--output-dir', $out, '--material-mode', 'nonlinear',
            '--solver-policy', 'canonical-cascade', '--beam-nodes', '10', '--beam-integration', 'lobatto',
            '--axial-compression-mn', '0.02', '--axial-preload-steps', '4',
            '--continuation', 'reversal-guarded', '--continuation-segment-substep-factor', '2',
            '--amplitudes-mm', '50,100,150,200', '--steps-per-segment', $c.steps, '--max-bisections', '8')
  @($Exe) + $argv | Out-File -Encoding utf8 "$out\invocation.txt"
  "campana=CAMP-F5.8d caso=$($c.name) exe_sha256=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$out\provenance.txt"
  $t0 = Get-Date
  & $Exe @argv *> "$out\driver.log"
  $rc = $LASTEXITCODE
  $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "rc=$rc segundos=$dt terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$out\provenance.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$out\DONE.txt" }
  "$($c.name): rc=$rc en $dt s"
}
