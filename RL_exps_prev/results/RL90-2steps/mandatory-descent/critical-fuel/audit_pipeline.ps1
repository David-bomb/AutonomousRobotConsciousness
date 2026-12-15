param([ValidateSet(1,2)][int]$Part)
$ErrorActionPreference = 'Stop'
$dir = $PSScriptRoot
$py = 'C:\Users\David\University\Diplom\venv\Scripts\python.exe'
function Run-Stage([string]$name, [object[]]$Arguments) {
    & $py -X utf8 -B (Join-Path $dir $name) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stage failed: $name" }
}
function Wait-File([string]$name) {
    while (!(Test-Path -LiteralPath (Join-Path $dir $name))) { Start-Sleep -Seconds 10 }
}
Wait-File 'terminal-fit.json'
$cal = Get-Content -LiteralPath (Join-Path $dir 'calibration.json') -Raw | ConvertFrom-Json
$stages = @()
if ($cal.eligible) {
    Wait-File 'choice.json'
    $choice = Get-Content -LiteralPath (Join-Path $dir 'choice.json') -Raw | ConvertFrom-Json
    $stages = @(103)
    if ($choice.qualifies) {
        if ($Part -eq 1) { Wait-File 'trips-101.json' } else { Wait-File 'trips-102.json' }
        $stages += (100 + $Part)
    }
}
if ($Part -eq 1) {
    Run-Stage 'check_data.py' (201..216)
    Run-Stage 'audit_rides.py' (@('terminal') + (233..236))
    if ($stages.Count -gt 0) { Run-Stage 'audit_rides.py' (@('natural') + $stages) }
} else {
    Run-Stage 'check_data.py' (217..232)
    Run-Stage 'audit_rides.py' (@('terminal') + (237..240))
    if ($stages.Count -gt 1) { Run-Stage 'audit_rides.py' @('natural',102) }
    Run-Stage 'audit_model.py' @()
    Run-Stage 'metrics.py' @()
}
