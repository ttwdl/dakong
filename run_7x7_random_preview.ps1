# Run a reproducible 7x7 random preview over the complete wavelength grid.

param(
    [ValidateRange(2, 64)]
    [int]$Count = 8,

    [int]$Seed = 20260710,

    [ValidateRange(1, 20)]
    [int]$Order = 7,

    [ValidateRange(64, 512)]
    [int]$GeometryGrid = 160,

    [switch]$Fresh
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$PythonExe = "C:\Users\23\.conda\envs\ToRCWA\python.exe"
$Script = Get-ChildItem -LiteralPath $PSScriptRoot -Filter "10_*.py" | Select-Object -First 1

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "ToRCWA Python not found: $PythonExe"
}
if ($null -eq $Script) {
    throw "7x7 preview script not found"
}

$Arguments = @(
    $Script.FullName,
    "--count", $Count,
    "--seed", $Seed,
    "--order", $Order,
    "--geometry-grid", $GeometryGrid
)
if ($Fresh) {
    $Arguments += "--fresh"
}

& $PythonExe @Arguments
exit $LASTEXITCODE
