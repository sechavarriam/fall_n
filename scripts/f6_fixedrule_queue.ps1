# CAMP-F6.7 y controles CAMP-F6.8: cola de corridas con concurrencia acotada.
#
# Lanza primero los controles cortos (recuento de los ganadores de septiembre a
# su propio piso y los dos controles de piso estricto hasta el final de la
# ventana) y despues las doce corridas a regla de conteo fija, pareadas por
# semilla. Mantiene -Max procesos vivos, en prioridad por debajo de lo normal.
#
# Es reanudable: un trabajo terminado deja su marca y no se repite, y una corrida
# del CA a medias se reanuda sola por ca_eval_cache.csv. Tras un reinicio del
# equipo basta volver a lanzar este script:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList `
#     '-NoProfile','-ExecutionPolicy','Bypass','-File','C:\MyLibs\fall_n\scripts\f6_fixedrule_queue.ps1'
param([int]$Max = 4)
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'

$root = 'C:\MyLibs\fall_n'
$bash = 'C:\Program Files\Git\bin\bash.exe'
$out  = "$root\data\output"
$log  = "$out\f67_queue.log"
function Say([string]$m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

$jobs = New-Object System.Collections.ArrayList

# La corrida ep de la semilla 20260719 va primero: sus diez evaluaciones
# iniciales son la comprobacion de equivalencia declarada con septiembre.
[void]$jobs.Add(@{ name = "f67 ep 20260719"; mark = "$out\f67_fixedrule_ep_s20260719\queue_done.txt"
  cmd = "cd /c/MyLibs/fall_n && bash scripts/f6_fixedrule.sh ep 20260719 data/output/f67_fixedrule_ep_s20260719" })

# --- CAMP-F6.8a: recuento de los ganadores de septiembre a su propio piso -----
# (los dos de la semilla 20260719 de ep y ga ya existen como _f12_*_loose)
$winners = @(
  'f60_ca_ep_s20260720','f60_ca_ep_s20260721',
  'f62_ga_s20260720','f62_ga_s20260721',
  'f61_random_s20260719','f61_random_s20260720','f61_random_s20260721',
  'f66_cmaes_s20260719','f66_cmaes_s20260720','f66_cmaes_s20260721')
foreach ($w in $winners) {
  $g = "data/output/$w/ca_best_genome.json"
  $floor = ((Get-Content "$root\$g" | Select-String 'KOBATHE_LM_ACCEPT_FLOOR').Line -replace '.*:\s*', '' -replace ',', '').Trim()
  $o = "data/output/_f13_${w}_own"
  [void]$jobs.Add(@{ name = "recount $w"; mark = "$out\_f13_${w}_own\queue_done.txt"
    cmd = "cd /c/MyLibs/fall_n && bash papers/f6-cultural-facilitator/tools/f74_rescore_pinned_floor.sh $w $g $floor $o" })
}
# --- CAMP-F6.8b: piso estricto hasta el final de la ventana --------------------
foreach ($p in @(@('ca19','f60_ca_ep_s20260719'), @('ga19','f62_ga_s20260719'))) {
  $g = "data/output/$($p[1])/ca_best_genome.json"
  $o = "data/output/_f13_$($p[0])_strictfull"
  [void]$jobs.Add(@{ name = "strict $($p[0])"; mark = "$out\_f13_$($p[0])_strictfull\queue_done.txt"
    cmd = "cd /c/MyLibs/fall_n && bash papers/f6-cultural-facilitator/tools/f74_rescore_pinned_floor.sh $($p[0])_strict $g 1e-7 $o" })
}
# --- CAMP-F6.7: regla de conteo fija, dos brazos, seis semillas ----------------
foreach ($seed in 20260719..20260724) {
  foreach ($model in @('ep','random')) {
    if ($seed -eq 20260719 -and $model -eq 'ep') { continue }   # ya esta en cabeza
    $o ="data/output/f67_fixedrule_${model}_s$seed"
    [void]$jobs.Add(@{ name = "f67 $model $seed"; mark = "$out\f67_fixedrule_${model}_s$seed\queue_done.txt"
      cmd = "cd /c/MyLibs/fall_n && bash scripts/f6_fixedrule.sh $model $seed $o" })
  }
}

Say "cola iniciada: $($jobs.Count) trabajos, max $Max concurrentes"
$running = New-Object System.Collections.ArrayList
$next = 0
while ($next -lt $jobs.Count -or $running.Count -gt 0) {
  foreach ($r in @($running)) {
    if ($r.proc.HasExited) {
      $rc = $r.proc.ExitCode
      Say "fin   $($r.job.name) rc=$rc"
      if ($rc -eq 0) { "rc=0 $(Get-Date -Format s)" | Out-File -Encoding utf8 $r.job.mark }
      [void]$running.Remove($r)
    }
  }
  while ($running.Count -lt $Max -and $next -lt $jobs.Count) {
    $j = $jobs[$next]; $next++
    if (Test-Path $j.mark) { Say "hecho $($j.name) (marca presente)"; continue }
    $p = Start-Process -FilePath $bash -ArgumentList '-c', "`"$($j.cmd)`"" -WindowStyle Hidden -PassThru
    $null = $p.Handle   # sin esto ExitCode queda vacio al terminar
    Say "lanza $($j.name) pid=$($p.Id)"
    [void]$running.Add(@{ job = $j; proc = $p })
  }
  Start-Sleep -Seconds 30
}
Say "cola terminada"
