# run_full_flow.ps1
#
# ASCII wrapper for Windows PowerShell.
# Usage:
#   .\run_full_flow.ps1 quick
#   .\run_full_flow.ps1 preview
#   .\run_full_flow.ps1 full

param(
    [ValidateSet("quick", "preview", "full")]
    [string]$Mode = "quick"
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$PythonExe = "C:\Users\23\.conda\envs\ToRCWA\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "ToRCWA Python not found:" -ForegroundColor Red
    Write-Host $PythonExe -ForegroundColor Red
    exit 1
}

function Run-ScriptByPrefix($Prefix, $ArgsForScript = @()) {
    $Script = Get-ChildItem -LiteralPath $PSScriptRoot -Filter "$Prefix*.py" | Select-Object -First 1
    if ($null -eq $Script) {
        Write-Host "Script not found for prefix $Prefix" -ForegroundColor Red
        exit 1
    }

    Write-Host "Running" $Script.Name -ForegroundColor Yellow
    & $PythonExe $Script.FullName @ArgsForScript
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed:" $Script.Name -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host ""
}

Write-Host "Using Python:" $PythonExe -ForegroundColor Cyan
Write-Host "Mode:" $Mode -ForegroundColor Cyan
Write-Host ""

Run-ScriptByPrefix "01_"
Run-ScriptByPrefix "02_"
Run-ScriptByPrefix "03_"
Run-ScriptByPrefix "04_"

if ($Mode -eq "quick") {
    Run-ScriptByPrefix "05_" @("quick")
    Run-ScriptByPrefix "09_" @("quick")
    Run-ScriptByPrefix "08_"
    Write-Host "Quick flow finished. Run this command for the complete 1024-code library:" -ForegroundColor Green
    Write-Host ".\run_full_flow.ps1 full" -ForegroundColor Green
    exit 0
}

if ($Mode -eq "preview") {
    Run-ScriptByPrefix "05_" @("preview")
    Run-ScriptByPrefix "09_" @("preview")
    Run-ScriptByPrefix "08_"
    Write-Host "Preview flow finished. Open this file to inspect spectra:" -ForegroundColor Green
    Write-Host "results/03_rcwa/spectra_phi_preview.svg" -ForegroundColor Green
    exit 0
}

Run-ScriptByPrefix "05_" @("full")
Run-ScriptByPrefix "09_" @("full")
Run-ScriptByPrefix "06_"
Run-ScriptByPrefix "09_" @("selected")
Run-ScriptByPrefix "07_"
Run-ScriptByPrefix "08_"

Write-Host "Full flow finished." -ForegroundColor Green
