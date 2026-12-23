# Builds the beta release zip. Run from anywhere: powershell -File tools\build_release.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$vt = Get-Content "src\version.py" -Raw
$ver = [regex]::Match($vt, 'APP_VERSION\s*=\s*"([^"]+)"').Groups[1].Value
$chan = [regex]::Match($vt, 'APP_CHANNEL\s*=\s*"([^"]+)"').Groups[1].Value
if (-not $ver -or -not $chan) { throw "Could not read version from src\version.py" }

$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m PyInstaller --noconfirm --clean "FISHAO-Star-Tracker.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$name = "FISHAO-Star-Tracker-v$ver-$chan"
$out = Join-Path $root "dist\$name"
foreach ($n in @('config.json', 'prices_cache.json', 'bounds_cache.json', 'sessions', 'debug_failed')) {
    Remove-Item -Recurse -Force (Join-Path $out $n) -ErrorAction SilentlyContinue
}

$zip = Join-Path $root "dist\$name-win64.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path $out -DestinationPath $zip
Write-Host "Done: $zip"
