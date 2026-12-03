# CAMP-F5.8, etapa a: miembro ciclico XFEM con y sin puente de barra en dos
# posiciones del plano. Declarada en
# papers/f5-xfem-arbitrary-rebar/campaigns/camp-f5.8-ablations.md antes de correr.
# La linea de comandos es la de campf55_R_nz4_20260824 (CAMP-F5.5); solo cambian
# la carpeta de salida, la cota del plano y la opcion que apaga el puente.
# Etapa b (particion de energia): el mismo cuadro de casos con el binario del
# arbol limpio del tag que lleva el parche f58b, con salida en campf58b_<caso>:
#   -Exe C:\MyLibs\fall_n-tag2\build-release\fall_n_reduced_rc_xfem_reference_benchmark.exe
#   -Prefix campf58b -Campaign CAMP-F5.8b -Only A0,A1,B0,B1,H0,H1,S0,S1,N0n
param([string]$Stamp = '20261202',
      [string]$Exe = 'C:\MyLibs\fall_n-tag\build-release\fall_n_reduced_rc_xfem_reference_benchmark.exe',
      [string]$Prefix = 'campf58',
      [string]$Campaign = 'CAMP-F5.8a',
      [string[]]$Only = @(),
      [string]$StepsPerSegment = '',   # vacio = el de la corrida base (4); se usa en la lectura de muestreo
      [string[]]$Extra = @(),          # opciones adicionales para todos los casos, separadas por comas
      [int]$TimeoutSeconds = 0)        # 0 = sin tope; con tope la corrida se detiene y queda rc=-998
$ErrorActionPreference = 'Continue'
$Extra = @($Extra | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })   # con -File la lista llega como una sola cadena
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = 'C:\MyLibs\fall_n'
$exe  = $Exe
$sha  = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
$base = Get-Content "$root\data\output\cyclic_validation\campf55_R_nz4_20260824\invocation.txt"
# base[0] = exe, base[1] = --output-dir, base[2] = carpeta, el resto son opciones.
$opts = $base[3..($base.Count - 1)]
$planeIdx = [array]::IndexOf($opts, '--xfem-crack-plane') + 1
$gentle = '0.0990147542977,0.0990147542977,0.990147542977'   # 8.1 grados, la de R-nz4
$horiz  = '0,0,1'                                            # la de la compuerta
$strong = '0.226107815823,0.361772505317,0.904431263292'     # la de R-strong
$cases = @(
  @{ name = 'A0'; z = '0.6'; n = $gentle; bridge = $true  },
  @{ name = 'A1'; z = '0.6'; n = $gentle; bridge = $false },
  @{ name = 'B0'; z = '0.7'; n = $gentle; bridge = $true  },
  @{ name = 'B1'; z = '0.7'; n = $gentle; bridge = $false },
  # Adenda del 2026-12-02: plano horizontal y de inclinacion fuerte.
  @{ name = 'H0'; z = '0.6'; n = $horiz;  bridge = $true  },
  @{ name = 'H1'; z = '0.6'; n = $horiz;  bridge = $false },
  @{ name = 'S0'; z = '0.6'; n = $strong; bridge = $true  },
  @{ name = 'S1'; z = '0.6'; n = $strong; bridge = $false },
  # Segunda adenda: plano fuera de la malla (la columna mide 3.2 m), miembro sin corte.
  @{ name = 'N0'; z = '5.0'; n = $horiz;  bridge = $true  },
  # N0 lo rechaza la guarda geometrica; N0d pasa la opcion de diagnostico que ofrece el driver.
  @{ name = 'N0d'; z = '5.0'; n = $horiz; bridge = $true; extra = @('--global-xfem-allow-degenerate-crack-planes') },
  # N0d falla en la guarda del puente (no hay cruce); N0n lo apaga.
  @{ name = 'N0n'; z = '5.0'; n = $horiz; bridge = $false; extra = @('--global-xfem-allow-degenerate-crack-planes') }
)
foreach ($c in $cases) {
  if ($Only.Count -gt 0 -and $Only -notcontains $c.name) { continue }
  $out = "$root\data\output\cyclic_validation\${Prefix}_$($c.name)_$Stamp"
  if (Test-Path "$out\DONE.txt") { "$($c.name): ya terminada"; continue }
  New-Item -ItemType Directory -Force $out | Out-Null
  $argv = @('--output-dir', $out) + $opts
  $argv[$planeIdx + 2] = "20:3:0,0,$($c.z):$($c.n)"
  if ($StepsPerSegment) { $argv[[array]::IndexOf($argv, '--steps-per-segment') + 1] = $StepsPerSegment }
  if (-not $c.bridge) { $argv += '--disable-global-xfem-crack-crossing-rebar' }
  if ($c.extra) { $argv += $c.extra }
  if ($Extra.Count -gt 0) { $argv += $Extra }
  @($exe) + $argv | Out-File -Encoding utf8 "$out\invocation.txt"
  "campana=$Campaign caso=$($c.name) exe_sha256=$sha lanzada $(Get-Date -Format s)" |
    Out-File -Encoding utf8 "$out\provenance.txt"
  $t0 = Get-Date
  if ($TimeoutSeconds -gt 0) {
    $proc = Start-Process -FilePath $exe -ArgumentList $argv -PassThru -WindowStyle Hidden `
      -RedirectStandardOutput "$out\driver.log" -RedirectStandardError "$out\driver.err.log"
    $null = $proc.Handle   # sin esto ExitCode queda vacio al terminar el proceso
    if ($proc.WaitForExit($TimeoutSeconds * 1000)) { $proc.WaitForExit(); $rc = $proc.ExitCode }
    else { $proc.Kill(); $rc = -998; "tope de $TimeoutSeconds s alcanzado" | Out-File -Append -Encoding utf8 "$out\provenance.txt" }
  } else {
    & $exe @argv *> "$out\driver.log"
    $rc = $LASTEXITCODE
  }
  $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
  "rc=$rc segundos=$dt terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$out\provenance.txt"
  if ($rc -eq 0) { "rc=0" | Out-File -Encoding utf8 "$out\DONE.txt" }
  "$($c.name): rc=$rc en $dt s"
}
