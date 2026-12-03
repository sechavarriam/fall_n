# CAMP-F5.7b: viga entallada de concreto simple (Petersson 1981, Fig. 7.15 y
# 8.16) con el driver de viga del arbol limpio del tag y el parche f57b.
# Declarada en papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.7-cohesive-verification.md
# antes de correr. Casos:
#   inert : compuerta de inercia del parche (repite beam_f51_phase0_elastic)
#   m4, m8, m16 : 4, 8 y 16 elementos en el ligamento (ny = 8, 16, 32)
#   x4, x8, x16 : las mismas mallas con el protocolo extendido
# Etapa c (ablandamiento de dos rectas), con el parche f57c:
#   -Exe ...\fall_n_reduced_rc_beam_three_point_benchmark_f57c.exe -Prefix campf57c
#   -Campaign CAMP-F5.7c -Stamp 20261203 -Extra '--cohesive-softening,two-line'
#   y para la energia -Only x4 -ExtendedDeflectionMm 30 -ExtendedSteps 1200
param([string]$Stamp = '20261202',
      [string]$Exe = 'C:\MyLibs\fall_n-tag2\build-release\fall_n_reduced_rc_beam_three_point_benchmark_f57b.exe',
      [string]$Prefix = 'campf57b',
      [string]$Campaign = 'CAMP-F5.7b',
      [string[]]$Only = @(),
      [string[]]$Extra = @(),          # opciones adicionales para los casos entallados, separadas por comas
      [string]$PeakDeflectionMm = '3',
      [string]$Steps = '300',
      [string]$ExtendedDeflectionMm = '15',
      [string]$ExtendedSteps = '600',
      [int]$TimeoutSeconds = 0)
$ErrorActionPreference = 'Continue'
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Extra = @($Extra | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
(Get-Process -Id $PID).PriorityClass = 'Idle'   # por debajo de las campanas largas (BelowNormal)
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = 'C:\MyLibs\fall_n\data\output\beam_validation'
New-Item -ItemType Directory -Force $root | Out-Null
$sha  = (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower()
$notched = @('--specimen', 'a3', '--no-bars', '--no-stirrups', '--bridge-mode', 'none',
             '--span-m', '2.0', '--section-b-mm', '50', '--section-h-mm', '200',
             '--concrete-material', 'elastic', '--concrete-ec-mpa', '30000',
             '--cohesive-ft-mpa', '3.33', '--cohesive-fracture-energy-nmm', '0.124',
             '--characteristic-length-mm', '9.009009', '--notch-depth-mm', '100',
             '--xfem-crack-plane', '1:0:0,0,1.0:0,0,1',
             '--nx', '1', '--nz', '161', '--bias-power', '1',
             '--peak-deflection-mm', $PeakDeflectionMm, '--steps', $Steps,
             '--continuation', 'fixed-increment') + $Extra
$extended = @($notched)
$extended[[array]::IndexOf($extended, '--peak-deflection-mm') + 1] = $ExtendedDeflectionMm
$extended[[array]::IndexOf($extended, '--steps') + 1] = $ExtendedSteps
$cases = @(
  @{ name = 'inert'; argv = @('--specimen', 'a3', '--concrete-material', 'elastic', '--no-crack-planes',
                              '--no-stirrups', '--peak-deflection-mm', '2', '--steps', '4',
                              '--continuation', 'fixed-increment') },
  @{ name = 'm4';  argv = $notched + @('--ny', '8') },
  @{ name = 'm8';  argv = $notched + @('--ny', '16') },
  # Lectura anadida: las mismas mallas hasta 15 mm en 600 pasos (energia
  # disipada D = W - P*delta/2). Las baratas van antes de la malla fina.
  @{ name = 'x4';  argv = $extended + @('--ny', '8') },
  @{ name = 'x8';  argv = $extended + @('--ny', '16') },
  @{ name = 'm16'; argv = $notched + @('--ny', '32') },
  @{ name = 'x16'; argv = $extended + @('--ny', '32') }
)
foreach ($c in $cases) {
  if ($Only.Count -gt 0 -and $Only -notcontains $c.name) { continue }
  $out = "$root\${Prefix}_$($c.name)_$Stamp"
  if (Test-Path "$out\DONE.txt") { "$($c.name): ya terminada"; continue }
  New-Item -ItemType Directory -Force $out | Out-Null
  $argv = @('--output-dir', $out) + $c.argv
  @($Exe) + $argv | Out-File -Encoding utf8 "$out\invocation.txt"
  "campana=$Campaign caso=$($c.name) exe_sha256=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$out\provenance.txt"
  $t0 = Get-Date
  if ($TimeoutSeconds -gt 0) {
    $proc = Start-Process -FilePath $Exe -ArgumentList $argv -PassThru -WindowStyle Hidden `
      -RedirectStandardOutput "$out\driver.log" -RedirectStandardError "$out\driver.err.log"
    $null = $proc.Handle
    if ($proc.WaitForExit($TimeoutSeconds * 1000)) { $proc.WaitForExit(); $rc = $proc.ExitCode }
    else { $proc.Kill(); $rc = -998; "tope de $TimeoutSeconds s alcanzado" | Out-File -Append -Encoding utf8 "$out\provenance.txt" }
  } else {
    & $Exe @argv *> "$out\driver.log"
    $rc = $LASTEXITCODE
  }
  $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "rc=$rc segundos=$dt terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$out\provenance.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$out\DONE.txt" }
  "$($c.name): rc=$rc en $dt s"
  "$(Get-Date -Format s) $($c.name): rc=$rc en $dt s" | Out-File -Append -Encoding utf8 "$root\${Prefix}_queue.log"
}
