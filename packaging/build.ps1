<#
.SYNOPSIS
    Build the Windows executables of ReShape (dist\ReShape\ReShape.exe and reshape-cli.exe) and check them.

.DESCRIPTION
    1. Sample inputs (build\samples) made with the project's Conda environment (.venv).
    2. PyInstaller with packaging\reshape.spec, run by the .venv interpreter (activated, so the
       DLLs of OpenCascade, Qt and NumPy are found). PyInstaller and its helpers are not part of
       the environment: they are read from -PyInstallerSite, a folder that holds the packages
       of packaging\requirements-build.txt (for example made with
       "pip install --target build\pyinstaller_site -r packaging\requirements-build.txt").
       The Conda environment is not modified.
    3. The installation check of the executable: reshape-cli.exe --self-test build\selftest (one job
       of each mode in the frozen worker process, the main window offscreen).
    4. dist\ReShape-<version>-win-x64.zip.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -PyInstallerSite build\pyinstaller_site
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PyInstallerSite,
    [string]$Conda = "",
    [switch]$SkipSelfTest
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $Root "build"
$Dist = Join-Path $Root "dist"
$App = Join-Path $Dist "ReShape"
$Env = Join-Path $Root ".venv"
$Site = (Resolve-Path $PyInstallerSite).Path

function Step([string]$Text) { Write-Host ""; Write-Host "==> $Text" -ForegroundColor Cyan }

if (-not $Conda) {
    foreach ($c in @($env:CONDA_EXE, "$env:ProgramData\miniconda3\Scripts\conda.exe",
                     "$env:USERPROFILE\miniconda3\Scripts\conda.exe")) {
        if ($c -and (Test-Path $c)) { $Conda = $c; break }
    }
}
if (-not $Conda) { throw "conda.exe not found: pass -Conda C:\path\to\conda.exe" }

function Invoke-EnvPython([string[]]$Arguments, [string]$PythonPath) {
    $old = $env:PYTHONPATH
    $env:PYTHONPATH = $PythonPath
    try {
        & $Conda run --no-capture-output -p $Env python @Arguments
        if ($LASTEXITCODE -ne 0) { throw "python $($Arguments -join ' ') failed ($LASTEXITCODE)" }
    } finally { $env:PYTHONPATH = $old }
}

Push-Location $Root
try {
    Step "Sample inputs (build\samples)"
    New-Item -ItemType Directory -Force $Build | Out-Null
    Invoke-EnvPython @("packaging\make_samples.py", (Join-Path $Build "samples")) ""

    Step "PyInstaller (dist\ReShape)"
    if (Test-Path $App) { Remove-Item -Recurse -Force $App }
    $started = Get-Date
    Invoke-EnvPython @("-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
                       "--distpath", $Dist, "--workpath", (Join-Path $Build "pyinstaller"),
                       "packaging\reshape.spec") "$Site;$Root\src;$Root\packaging"
    $files = Get-ChildItem $App -Recurse -File
    $mb = [math]::Round(($files | Measure-Object Length -Sum).Sum / 1MB, 1)
    Write-Host "Built in $([math]::Round(((Get-Date) - $started).TotalSeconds)) s: $($files.Count) files, $mb MB"

    if (-not $SkipSelfTest) {
        Step "Self-test of the executable"
        $report = Join-Path $Build "selftest"
        if (Test-Path $report) { Remove-Item -Recurse -Force $report }
        $p = Start-Process -FilePath (Join-Path $App "reshape-cli.exe") -ArgumentList @("--self-test", "`"$report`"") `
            -PassThru -NoNewWindow
        if (-not $p.WaitForExit(1800000)) {
            & taskkill /T /F /PID $p.Id | Out-Null
            throw "The self-test did not finish within 30 minutes (process tree stopped)"
        }
        $json = Join-Path $report "selftest.json"
        if (-not (Test-Path $json)) { throw "The self-test wrote no report (exit code $($p.ExitCode))" }
        $result = Get-Content $json -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($c in $result.checks) {
            $mark = if ($c.ok) { "PASS" } else { "FAIL" }
            Write-Host ("  {0}  {1,-10} {2,8:N1} s  {3}" -f $mark, $c.name, $c.seconds, $c.error)
        }
        if (-not $result.passed) { throw "The self-test failed: see $json" }
    }

    Step "Archive"
    $version = (& $Conda run -p $Env python -c "import sys; sys.path.insert(0, 'src'); import reshape; print(reshape.__version__)").Trim()
    $zip = Join-Path $Dist "ReShape-$version-win-x64.zip"
    if (Test-Path $zip) { Remove-Item -Force $zip }
    Compress-Archive -Path $App -DestinationPath $zip -CompressionLevel Optimal
    Write-Host "Archive: $zip"
} finally {
    Pop-Location
}
