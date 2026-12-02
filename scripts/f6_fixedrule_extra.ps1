# CAMP-F6.7: dos corridas adelantadas (semilla 20260724, los dos brazos) para
# ocupar los dos nucleos fisicos que la cola deja libres con -Max 4.
#
# Son las dos ultimas de la cola (scripts/f6_fixedrule_queue.ps1) y se lanzan con
# el mismo script y el mismo binario, asi que el diseno pareado no cambia. Para
# que la cola no las relance cuando llegue a ellas, este script deja la marca
# queue_done.txt ANTES de correr, con el texto "EN CURSO". Al terminar con rc=0
# la reescribe; si termina mal la borra, y la cola (o un relanzamiento de este
# script) la repite reanudando por ca_eval_cache.csv.
#
# Tras un reinicio del equipo hay que relanzar TAMBIEN este script, porque la
# marca "EN CURSO" queda en disco y la cola saltaria las dos corridas:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList `
#     '-NoProfile','-ExecutionPolicy','Bypass','-File','C:\MyLibs\fall_n\scripts\f6_fixedrule_extra.ps1'
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$root = 'C:\MyLibs\fall_n'
$bash = 'C:\Program Files\Git\bin\bash.exe'
$out  = "$root\data\output"
$log  = "$out\f67_queue.log"
function Say([string]$m) { "$(Get-Date -Format s) [extra] $m" | Out-File -Append -Encoding utf8 $log }

$seed = 20260724
$running = @()
foreach ($model in @('ep', 'random')) {
  $dir  = "$out\f67_fixedrule_${model}_s$seed"
  $mark = "$dir\queue_done.txt"
  if ((Test-Path $mark) -and -not ((Get-Content $mark -Raw) -match 'EN CURSO')) {
    Say "hecho f67 $model $seed (marca presente)"; continue
  }
  New-Item -ItemType Directory -Force $dir | Out-Null
  "EN CURSO por f6_fixedrule_extra.ps1 desde $(Get-Date -Format s)" | Out-File -Encoding utf8 $mark
  $cmd = "cd /c/MyLibs/fall_n && bash scripts/f6_fixedrule.sh $model $seed data/output/f67_fixedrule_${model}_s$seed"
  $p = Start-Process -FilePath $bash -ArgumentList '-c', "`"$cmd`"" -WindowStyle Hidden -PassThru
  $null = $p.Handle
  Say "lanza f67 $model $seed pid=$($p.Id)"
  $running += @{ model = $model; mark = $mark; proc = $p }
}
foreach ($r in $running) {
  $r.proc.WaitForExit()
  $rc = $r.proc.ExitCode
  Say "fin   f67 $($r.model) $seed rc=$rc"
  if ($rc -eq 0) { "rc=0 $(Get-Date -Format s)" | Out-File -Encoding utf8 $r.mark }
  else { Remove-Item $r.mark -ErrorAction SilentlyContinue }
}
Say "corridas adelantadas terminadas"
