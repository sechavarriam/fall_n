# F5, corridas para figuras: repite una corrida archivada del driver de viga
# con cuadros VTK (malla con desplazamientos y estado por punto de Gauss),
# con el ejecutable del arbol del tag que lleva el parche f58v. No son
# corridas de evidencia: no fijan lecturas nuevas. Guarda invocacion,
# procedencia y, si se da, un tope de tiempo.
#
#   -From   carpeta de la corrida archivada (se leen sus argumentos de
#           invocation.txt, sin el ejecutable ni --output-dir)
#   -Out    carpeta de salida nueva
#   -Extra  opciones que se anaden al final, separadas por comas
param([Parameter(Mandatory = $true)][string]$From,
      [Parameter(Mandatory = $true)][string]$Out,
      [string]$Exe = 'C:\MyLibs\fall_n-tag2\build-release\fall_n_reduced_rc_beam_three_point_benchmark_f57v.exe',
      [string[]]$Extra = @('--vtk-every', '1'),
      [string]$Label = 'F5 figuras',
      [string]$Priority = 'Idle',
      [int]$TimeoutSeconds = 0)
$ErrorActionPreference = 'Continue'
$Extra = @($Extra | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
(Get-Process -Id $PID).PriorityClass = $Priority
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
# invocation.txt de las corridas de agosto es una sola linea con el ejecutable
# entre comillas, --output-dir, la carpeta, las opciones y a veces una nota
# entre parentesis al final.
$line = ((Get-Content "$From\invocation.txt" -Raw) -split "`r?`n")[0].Trim()
$line = $line -replace '\s*\(.*$', ''
if ($line.StartsWith('"')) { $line = $line -replace '^"[^"]*"\s*', '' } else { $line = $line -replace '^\S+\s*', '' }
$tokens = @($line -split '\s+' | Where-Object { $_ })
$i = [array]::IndexOf($tokens, '--output-dir')
if ($i -ne 0) { throw "invocation.txt de $From no empieza por --output-dir tras el ejecutable" }
$opts = @($tokens[2..($tokens.Count - 1)])
New-Item -ItemType Directory -Force $Out | Out-Null
$argv = @('--output-dir', $Out) + $opts + $Extra
@($Exe) + $argv | Out-File -Encoding utf8 "$Out\invocation.txt"
$sha = (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower()
"$Label; repite $From; exe_sha256=$sha lanzada $(Get-Date -Format s)" | Out-File -Encoding utf8 "$Out\provenance.txt"
$t0 = Get-Date
$proc = Start-Process -FilePath $Exe -ArgumentList $argv -PassThru -WindowStyle Hidden -WorkingDirectory 'C:\MyLibs\fall_n' `
  -RedirectStandardOutput "$Out\driver.log" -RedirectStandardError "$Out\driver.err.log"
$null = $proc.Handle
if ($TimeoutSeconds -gt 0) {
  if ($proc.WaitForExit($TimeoutSeconds * 1000)) { $proc.WaitForExit(); $rc = $proc.ExitCode }
  else { $proc.Kill(); $rc = -998; "tope de $TimeoutSeconds s alcanzado" | Out-File -Append -Encoding utf8 "$Out\provenance.txt" }
} else { $proc.WaitForExit(); $rc = $proc.ExitCode }
$dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
"rc=$rc segundos=$dt terminada $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 "$Out\provenance.txt"
"$Out : rc=$rc en $dt s"
