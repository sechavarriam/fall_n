# Configura y compila targets en un arbol del tag campaigns-2026-09 (por defecto
# el segundo arbol limpio, C:\MyLibs\fall_n-tag2, donde se aplican los parches
# declarados de las campanas nuevas). Misma configuracion que build_tag.ps1 del
# primer arbol. Deja configure.log, build_<sello>.log y build_status.txt en el
# arbol. Se lanza desacoplado con Start-Process.
param(
  [string]$Root = 'C:\MyLibs\fall_n-tag2',
  [string[]]$Targets = @('fall_n_xfem_enrichment_test'),
  [int]$Jobs = 4,
  [string]$Stamp = (Get-Date -Format 'yyyyMMdd_HHmmss')
)
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$bld = "$Root\build-release"
$t0 = Get-Date
$status = "$Root\build_status_$Stamp.txt"
"inicio $t0 targets=$($Targets -join ',')" | Out-File -Encoding utf8 $status
$rcConf = 0
if (-not (Test-Path "$bld\build.ninja")) {
  cmake -S $Root -B $bld -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/cc.exe -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/c++.exe `
    -DFALL_N_ENABLE_COMMON_PCH=ON -DFALL_N_WERROR=ON "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -Wno-error" `
    *> "$Root\configure.log"
  $rcConf = $LASTEXITCODE
  "configure rc=$rcConf $(Get-Date)" | Out-File -Append -Encoding utf8 $status
}
$rcBuild = -1
if ($rcConf -eq 0) {
  cmake --build $bld --target @Targets -j $Jobs *> "$Root\build_$Stamp.log"
  $rcBuild = $LASTEXITCODE
  "build rc=$rcBuild $(Get-Date)" | Out-File -Append -Encoding utf8 $status
}
$dt = (Get-Date) - $t0
"DONE configure=$rcConf build=$rcBuild minutos=$([math]::Round($dt.TotalMinutes,1))" | Out-File -Append -Encoding utf8 $status
