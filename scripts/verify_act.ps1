[CmdletBinding()]
param(
    [string]$IsaacPython = 'C:\IsaacLab3\.venv\Scripts\python.exe',
    [string]$LeRobotPython = '.venv/Scripts/python.exe',
    [string[]]$Episode = @(),
    [string]$Dataset,
    [ValidateRange(0, 2147483647)][int]$Repeat = 1,
    [ValidateRange(1, 3600)][int]$CameraSeconds = 60,
    [ValidateRange(0, 3600)][int]$IntervalSeconds = 5,
    [switch]$ProbeCameras,
    [string]$Reports = 'outputs/act/checks'
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $null = New-Item -ItemType Directory -Path $Reports -Force
    $testScratch = Join-Path $Reports ("pytest-" + [Guid]::NewGuid().ToString("N"))
    if ($ProbeCameras) {
        $cameraSdk = Join-Path (Get-Location) 'logs/camera_sdk'
        if (Test-Path -LiteralPath $cameraSdk) {
            $env:PYTHONPATH = "$cameraSdk$([IO.Path]::PathSeparator)$env:PYTHONPATH"
        }
    }
    for ($iteration = 1; $Repeat -eq 0 -or $iteration -le $Repeat; $iteration++) {
        Write-Host "ACT verification pass $iteration"
        & $IsaacPython -m pytest -p no:cacheprovider --basetemp $testScratch -q --tb=short
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        for ($index = 0; $index -lt $Episode.Length; $index++) {
            $audit = Join-Path $Reports ('audit-{0}-{1}.json' -f $iteration, $index)
            & $IsaacPython scripts/act_pipeline.py audit $Episode[$index] --report $audit
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        if ($Dataset) {
            $audit = Join-Path $Reports ("dataset-$iteration.json")
            & $LeRobotPython scripts/act_pipeline.py audit-dataset $Dataset --report $audit
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        if ($ProbeCameras) {
            $cameraReport = Join-Path $Reports 'cameras.jsonl'
            & $IsaacPython scripts/act_pipeline.py cameras --seconds $CameraSeconds --report $cameraReport
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        if ($Repeat -eq 0 -or $iteration -lt $Repeat) { Start-Sleep -Seconds $IntervalSeconds }
    }
} finally {
    Pop-Location
}
