# CAMP-F2.11: serie con gravedad. Las quince corridas acopladas del edificio,
# en el orden declarado, con varios trabajadores en paralelo.
# Declarada en papers/f2-building-multisite-fe2/campaigns/camp-f2.11-gravity-series.md.
#
# Cada trabajador toma la primera corrida de la lista que no esta terminada ni
# tomada por otro (reclamo atomico en <Root>\claims\<Id>.txt) y la lanza con
# f2_gravity_run.ps1, un hilo, desde el ejecutable sellado. Reanudable: salta
# la corrida cuya carpeta tiene run_status.txt con DONE, libera los reclamos de
# trabajadores muertos y aparta la carpeta de una corrida interrumpida antes de
# repetirla. Una corrida que termina con error tambien deja DONE y no se repite.
#
# Uso (se lanza desacoplado, los trabajadores quedan ocultos):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\f2_gravity_series.ps1 -Skip C12q
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\f2_gravity_series.ps1 -Workers 1 -Only C12q
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\f2_gravity_series.ps1 -List
# La primera tanda lleva un solo punto de doce dominios (-Skip C12q). El
# segundo se suelta con -Only C12q cuando se conoce la memoria del primero.
# Tras un reinicio basta relanzar la misma orden.
param(
  [string]$Exe = 'C:\MyLibs\fall_n-tag3\build-release\fall_n_lshaped_multiscale_16_f211.exe',
  [string]$Root = 'C:\MyLibs\fall_n\data\output\camp_f211',
  [int]$Workers = 4,
  [string]$Skip = '',
  [string]$Only = '',
  [string]$Priority = 'BelowNormal',
  [string]$Duration = '10',
  [switch]$Worker,
  [switch]$List
)
$ErrorActionPreference = 'Continue'
$self = $MyInvocation.MyCommand.Path
$runner = Join-Path (Split-Path $self) 'f2_gravity_run.ps1'
$log = "$Root\series_queue.log"
$claims = "$Root\claims"
$skipList = @($Skip -split ',' | Where-Object { $_ })
$onlyList = @($Only -split ',' | Where-Object { $_ })

# Conjuntos de dominios (elementos macro), los de agosto.
$S1 = '4'
$S3 = '0,1,4'
$S6 = '0,1,4,235,236,239'
$S12 = '0,1,4,235,236,239,308,9,8,7,6,11'
$PL = '0,1,5,6,235,239'
$PH = '3,4,8,9,227,231'
# Relajacion y avance de los locales en la ventana.
$const = '--fe2-relax 0.70'
$dyn = '--fe2-relax 0.70 --fe2-aitken-relaxation'
$evolve = '--fe2-relax 0.70 --fe2-aitken-relaxation --fe2-evolve-locals-in-hybrid'
# Orden de la cola declarado: los puntos de doce marcan el tiempo total.
$runs = @(
  @{ id = 'C12n'; sites = $S12; relax = $evolve; order = 'nd' },
  @{ id = 'C12q'; sites = $S12; relax = $evolve; order = 'qmd' },
  @{ id = 'K1n';  sites = $S6;  relax = $const;  order = 'nd' },
  @{ id = 'K1q';  sites = $S6;  relax = $const;  order = 'qmd' },
  @{ id = 'K2n';  sites = $S6;  relax = $dyn;    order = 'nd' },
  @{ id = 'C06n'; sites = $S6;  relax = $evolve; order = 'nd' },
  @{ id = 'C06q'; sites = $S6;  relax = $evolve; order = 'qmd' },
  @{ id = 'PLn';  sites = $PL;  relax = $evolve; order = 'nd' },
  @{ id = 'PLq';  sites = $PL;  relax = $evolve; order = 'qmd' },
  @{ id = 'PHn';  sites = $PH;  relax = $evolve; order = 'nd' },
  @{ id = 'PHq';  sites = $PH;  relax = $evolve; order = 'qmd' },
  @{ id = 'C03n'; sites = $S3;  relax = $evolve; order = 'nd' },
  @{ id = 'C03q'; sites = $S3;  relax = $evolve; order = 'qmd' },
  @{ id = 'C01n'; sites = $S1;  relax = $evolve; order = 'nd' },
  @{ id = 'C01q'; sites = $S1;  relax = $evolve; order = 'qmd' }
)

function Get-RunArgs($r) {
  return "--fe2-site-elements $($r.sites) --local-family continuum-kobathe-hex27 " +
         "--duration $Duration --fe2-phase2-dt 0.02 --fe2-max-staggered 8 --fe2-tol 0.03 " +
         "--fe2-recovery-policy hybrid_observation_window $($r.relax) " +
         "--local-vtk-profile publication --local-vtk-interval 25 --gravity-preload"
}

function Write-QueueLog([string]$line) {
  $text = "$(Get-Date -Format s) $line"
  for ($i = 0; $i -lt 40; $i++) {
    try { Add-Content -Path $log -Value $text -Encoding utf8 -ErrorAction Stop; return }
    catch { Start-Sleep -Milliseconds 250 }
  }
}

function Test-RunDone([string]$id) {
  $status = "$Root\$id\run_status.txt"
  return ((Test-Path $status) -and (Select-String -Path $status -Pattern '^DONE' -Quiet))
}

# Un reclamo esta vivo si lo escribio un proceso que sigue corriendo (mismo
# pid e instante de arranque) o si tiene menos de 30 s (se esta escribiendo).
function Test-ClaimAlive([string]$path) {
  if (((Get-Date) - (Get-Item $path).LastWriteTime).TotalSeconds -lt 30) { return $true }
  $parts = @("$(Get-Content $path -TotalCount 1)" -split ' ')
  if ($parts.Count -lt 2 -or -not $parts[0]) { return $false }
  $p = Get-Process -Id ([int]$parts[0]) -ErrorAction SilentlyContinue
  if (-not $p) { return $false }
  return ($p.StartTime.Ticks -eq [long]$parts[1])
}

function Request-RunClaim([string]$id) {
  $path = "$claims\$id.txt"
  try {
    $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
  } catch { return $false }
  $me = Get-Process -Id $PID
  $bytes = [System.Text.Encoding]::ASCII.GetBytes("$PID $($me.StartTime.Ticks) $(Get-Date -Format s)")
  $fs.Write($bytes, 0, $bytes.Length)
  $fs.Close()
  return $true
}

function Get-RunState([string]$id) {
  if (Test-RunDone $id) { return 'terminada: ' + (Get-Content "$Root\$id\run_status.txt" -Tail 1) }
  if (Test-Path "$claims\$id.txt") {
    if (Test-ClaimAlive "$claims\$id.txt") { return 'en curso (' + (Get-Content "$claims\$id.txt" -TotalCount 1) + ')' }
    return 'reclamo huerfano'
  }
  if (Test-Path "$Root\$id\run_status.txt") { return 'interrumpida' }
  return 'pendiente'
}

if ($List) {
  foreach ($r in $runs) {
    "{0,-5} {1,-4} {2}" -f $r.id, $r.order, (Get-RunState $r.id)
    "      $(Get-RunArgs $r)"
  }
  exit 0
}

New-Item -ItemType Directory -Force $Root, $claims | Out-Null

if ($Worker) {
  (Get-Process -Id $PID).PriorityClass = $Priority
  while ($true) {
    $picked = $null
    foreach ($r in $runs) {
      if ($skipList -contains $r.id) { continue }
      if ($onlyList.Count -gt 0 -and -not ($onlyList -contains $r.id)) { continue }
      if (Test-RunDone $r.id) { continue }
      if (Request-RunClaim $r.id) { $picked = $r; break }
    }
    if (-not $picked) { break }
    $id = $picked.id
    $out = "$Root\$id"
    if (Test-Path $out) {
      # Carpeta de una corrida interrumpida: se aparta y se repite desde cero.
      $aside = "${out}_interrumpida_$(Get-Date -Format yyyyMMdd_HHmmss)"
      Rename-Item $out $aside
      Write-QueueLog "${id}: carpeta interrumpida apartada en $aside"
    }
    if ($picked.order -eq 'qmd') { $env:PETSC_OPTIONS = '-pc_factor_mat_ordering_type qmd' }
    else { Remove-Item Env:PETSC_OPTIONS -ErrorAction SilentlyContinue }
    Write-QueueLog "lanza $id (trabajador $PID, orden $($picked.order))"
    & powershell -NoProfile -ExecutionPolicy Bypass -File $runner -Exe $Exe -OutDir $out `
      -RunArgs (Get-RunArgs $picked) -Priority $Priority
    $last = '(sin run_status.txt)'
    if (Test-Path "$out\run_status.txt") { $last = Get-Content "$out\run_status.txt" -Tail 1 }
    Write-QueueLog "fin   ${id}: $last"
    Remove-Item "$claims\$id.txt" -ErrorAction SilentlyContinue
  }
  Write-QueueLog "trabajador $PID sin corridas por tomar, sale"
  exit 0
}

# Modo lanzador: libera reclamos huerfanos y arranca los trabajadores.
Get-ChildItem $claims -Filter *.txt -ErrorAction SilentlyContinue | ForEach-Object {
  if (-not (Test-ClaimAlive $_.FullName)) {
    Write-QueueLog "reclamo huerfano de $($_.BaseName), se libera"
    Remove-Item $_.FullName
  }
}
Write-QueueLog "lanzador: $Workers trabajadores, prioridad $Priority, skip='$Skip', only='$Only', duracion $Duration"
for ($k = 0; $k -lt $Workers; $k++) {
  $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $self, '-Worker',
               '-Exe', $Exe, '-Root', $Root, '-Priority', $Priority, '-Duration', $Duration)
  if ($Skip) { $argList += @('-Skip', $Skip) }
  if ($Only) { $argList += @('-Only', $Only) }
  Start-Process powershell -ArgumentList $argList -WindowStyle Hidden
  Start-Sleep -Seconds 3
}
