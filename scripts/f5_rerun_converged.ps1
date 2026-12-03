# CAMP-F5.8, rederivacion de corridas archivadas con el cortante convergido.
# Repite una corrida archivada del driver ciclico XFEM con su misma linea de
# comandos (invocation.txt de la carpeta de origen) y solo cambia el ejecutable
# y la carpeta de salida. El ejecutable por defecto es el del arbol limpio del
# tag con el parche f58c, que anade global_xfem_energy_partition.csv con el
# cortante tomado antes de confirmar el paso. Declarada en
# papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.8-ablations.md antes de correr.
#   -Sources campf55_R_z050_20260824,campf55_K_totallag_20260824
#   salida: <origen con el prefijo cambiado>_<Stamp>, p. ej. campf55c_R_z050_20261202
param([string[]]$Sources = @(),
      [string]$Exe = 'C:\MyLibs\fall_n-tag2\build-release\fall_n_reduced_rc_xfem_reference_benchmark.exe',
      [string]$FromPrefix = 'campf55',
      [string]$Prefix = 'campf55c',
      [string]$Campaign = 'CAMP-F5.8 rederivacion',
      [string]$Stamp = '20261202')
$ErrorActionPreference = 'Continue'
$Sources = @($Sources | ForEach-Object { $_ -split ',' } | Where-Object { $_ })   # con -File la lista llega como una sola cadena
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = 'C:\MyLibs\fall_n\data\output\cyclic_validation'
$sha  = (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower()
foreach ($src in $Sources) {
  $base = Get-Content "$root\$src\invocation.txt"
  if (-not $base -or $base[1] -ne '--output-dir') { "${src}: invocation.txt ausente o con otro formato"; continue }
  # base[0] = exe, base[1] = --output-dir, base[2] = carpeta, el resto son opciones.
  $opts = $base[3..($base.Count - 1)]
  # campf55T_<x> (serie de tangente) queda como T_<x>.
  $name = (($src -replace "^${FromPrefix}T_", 'T_') -replace "^${FromPrefix}_", '') -replace '_\d{8}$', ''
  $out  = "$root\${Prefix}_${name}_$Stamp"
  if (Test-Path "$out\DONE.txt") { "${name}: ya terminada"; continue }
  New-Item -ItemType Directory -Force $out | Out-Null
  $argv = @('--output-dir', $out) + $opts
  @($Exe) + $argv | Out-File -Encoding utf8 "$out\invocation.txt"
  "campana=$Campaign origen=$src exe_sha256=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$out\provenance.txt"
  $t0 = Get-Date
  & $Exe @argv *> "$out\driver.log"
  $rc = $LASTEXITCODE
  $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "rc=$rc segundos=$dt terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$out\provenance.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$out\DONE.txt" }
  "${name}: rc=$rc en $dt s"
}
