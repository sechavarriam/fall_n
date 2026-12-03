# CAMP-F2.11 -- lanza UNA corrida del driver del edificio desde una copia
# sellada del ejecutable, a prioridad Idle (o la de -Priority) y con un hilo, y deja run.log,
# run.err.log, run_status.txt (salida, reloj, memoria pico) y run_modules.txt
# (DLL cargadas) en la carpeta de salida.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File f211_run.ps1 `
#        -Exe <copia sellada> -OutDir <carpeta> -RunArgs "<argumentos>"
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  [Parameter(Mandatory = $true)][string]$OutDir,
  [string]$RunArgs = '',
  [string]$WorkDir = 'C:\MyLibs\fall_n',
  [string]$Priority = 'Idle'
)
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = $Priority
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$status = Join-Path $OutDir 'run_status.txt'
$t0 = Get-Date
"inicio $($t0.ToString('yyyy-MM-dd HH:mm:ss')) exe=$Exe args=--output-root $OutDir $RunArgs" |
  Out-File -Encoding utf8 $status
# Entorno y huella del ejecutable, aparte porque invocation.txt solo guarda argv.
$petsc = if ($env:PETSC_OPTIONS) { $env:PETSC_OPTIONS } else { '(sin definir, PETSc usa nested dissection por defecto)' }
@("exe_sha256 = $((Get-FileHash $Exe -Algorithm SHA256).Hash.ToLower())",
  "PETSC_OPTIONS = $petsc",
  "OMP_NUM_THREADS = $($env:OMP_NUM_THREADS)",
  "OPENBLAS_NUM_THREADS = $($env:OPENBLAS_NUM_THREADS)") |
  Out-File -Encoding utf8 (Join-Path $OutDir 'run_environment.txt')
$p = Start-Process -FilePath $Exe -ArgumentList "--output-root $OutDir $RunArgs" `
  -WorkingDirectory $WorkDir -RedirectStandardOutput (Join-Path $OutDir 'run.log') `
  -RedirectStandardError (Join-Path $OutDir 'run.err.log') -PassThru -WindowStyle Hidden
$null = $p.Handle   # sin esto ExitCode y TotalProcessorTime quedan vacios al salir
try { $p.PriorityClass = $Priority } catch {}
$peakWs = 0L
$peakPriv = 0L
$modulesDone = $false
while (-not $p.HasExited) {
  try {
    $p.Refresh()
    if ($p.PeakWorkingSet64 -gt $peakWs) { $peakWs = $p.PeakWorkingSet64 }
    if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 }
    if (-not $modulesDone -and ((Get-Date) - $t0).TotalSeconds -gt 12) {
      $p.Modules | ForEach-Object { $_.FileName } |
        Out-File -Encoding utf8 (Join-Path $OutDir 'run_modules.txt')
      $modulesDone = $true
    }
  } catch {}
  Start-Sleep -Seconds 2
}
$p.WaitForExit()
$dt = (Get-Date) - $t0
$cpu = 0.0
try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch {}
("DONE exit={0} wall_s={1} cpu_s={2} peak_ws_mb={3} peak_private_mb={4} pid={5} fin={6}" -f `
  $p.ExitCode, [math]::Round($dt.TotalSeconds, 1), [math]::Round($cpu, 1), `
  [math]::Round($peakWs / 1MB, 1), [math]::Round($peakPriv / 1MB, 1), $p.Id, `
  (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')) | Out-File -Append -Encoding utf8 $status
