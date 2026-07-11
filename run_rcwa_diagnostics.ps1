# Unified RCWA diagnostics and provisional SOS geometry screening.

param(
    [ValidateSet("metrics", "order", "grid", "upper", "spectral", "cross-solver", "geometry", "all")]
    [string]$Stage = "metrics",

    [switch]$Fresh,
    [switch]$SkipCommercialRun
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$PythonExe = "C:\Users\23\.conda\envs\ToRCWA\python.exe"
$Script = Get-ChildItem -LiteralPath $PSScriptRoot -Filter "11_*.py" | Select-Object -First 1
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "ToRCWA Python not found: $PythonExe"
}
if ($null -eq $Script) {
    throw "RCWA diagnostic script not found"
}

$Arguments = @($Script.FullName, $Stage)
if ($Fresh) {
    $Arguments += "--fresh"
}
if ($SkipCommercialRun) {
    $Arguments += "--skip-commercial-run"
}

& $PythonExe @Arguments
exit $LASTEXITCODE
