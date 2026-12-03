# CAMP-F2.11: compuertas solo globales E0 (sin gravedad) y G (con gravedad) y
# compuerta acoplada E1 (un dominio, sin gravedad),
# una tras otra, a prioridad Idle y con un hilo. Reanudable: salta la corrida
# cuya carpeta ya tiene run_status.txt con DONE. Se lanza desacoplado:
#   Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','C:\MyLibs\fall_n\scripts\f2_gravity_gates.ps1' -WindowStyle Hidden
# Declarada en papers/f2-building-multisite-fe2/campaigns/camp-f2.11-gravity-series.md.
param([string]$Exe = 'C:\MyLibs\fall_n-tag3\build-release\fall_n_lshaped_multiscale_16_f211.exe',
      [string]$Root = 'C:\MyLibs\fall_n\data\output\camp_f211')
$ErrorActionPreference = 'Continue'
$runner = 'C:\MyLibs\fall_n\scripts\f2_gravity_run.ps1'
$log = "$Root\gates_queue.log"
New-Item -ItemType Directory -Force $Root | Out-Null
$common = '--global-only --adaptive-ts --duration 10 --fe2-phase2-dt 0.02'
# E1: un dominio (elemento 4), sin gravedad, argumentos de camp_f24/s01 en el
# mismo orden. Ordenamiento por defecto de PETSc (nd), como s01.
$coupled = '--fe2-site-elements 4 --local-family continuum-kobathe-hex27 --duration 10 ' +
           '--fe2-phase2-dt 0.02 --fe2-max-staggered 8 --fe2-tol 0.03 ' +
           '--fe2-recovery-policy hybrid_observation_window --fe2-relax 0.70 ' +
           '--fe2-aitken-relaxation --fe2-evolve-locals-in-hybrid ' +
           '--local-vtk-profile publication --local-vtk-interval 25'
Remove-Item Env:PETSC_OPTIONS -ErrorAction SilentlyContinue
$runs = @(
  @{ id = 'E0'; args = $common },
  @{ id = 'G';  args = "$common --gravity-preload" },
  @{ id = 'E1'; args = $coupled }
)
foreach ($r in $runs) {
  $out = "$Root\$($r.id)"
  $status = "$out\run_status.txt"
  if ((Test-Path $status) -and (Select-String -Path $status -Pattern '^DONE' -Quiet)) {
    "$(Get-Date -Format s) $($r.id): ya terminada" | Out-File -Append -Encoding utf8 $log
    continue
  }
  "$(Get-Date -Format s) lanza $($r.id)" | Out-File -Append -Encoding utf8 $log
  & powershell -NoProfile -ExecutionPolicy Bypass -File $runner -Exe $Exe -OutDir $out -RunArgs $r.args
  "$(Get-Date -Format s) fin   $($r.id): $(Get-Content $status -Tail 1)" | Out-File -Append -Encoding utf8 $log
}
