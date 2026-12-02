# Builds the Windows version of Panchromium: a portable zip and (if Inno Setup is installed) a Setup.exe.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#
# Steps:
#   1. make a clean venv in packaging\.build-venv with only what the app needs (first time only)
#   2. PyInstaller freezes the app into packaging\dist\Panchromium\  (Panchromium.exe + _internal\)
#   3. copy our LICENSE/NOTICE and every library's licence next to it
#   4. zip that folder         -> packaging\dist\Panchromium-<version>-portable.zip
#   5. Inno Setup (installer.iss) -> packaging\dist\Panchromium-<version>-Setup.exe
#
# Options:  -Fresh  delete the build venv and start over (after changing requirements-build.txt)
#           -NoZip  skip the zip;  -NoInstaller  skip the Setup.exe
#           -Console  keep a terminal window behind the app to read errors (for testing only)

param([switch]$Fresh, [switch]$NoZip, [switch]$NoInstaller, [switch]$Console)
$ErrorActionPreference = "Stop"

$Here = $PSScriptRoot
$Root = Split-Path $Here -Parent
$Venv = Join-Path $Here ".build-venv"
$Py   = Join-Path $Venv "Scripts\python.exe"
$Dist = Join-Path $Here "dist"
$Work = Join-Path $Here "build"
$App  = Join-Path $Dist "Panchromium"

# The version comes from pyproject.toml, so there is only one place to change it.
$Version = (Select-String -Path (Join-Path $Root "pyproject.toml") -Pattern '^version\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
Write-Host "== Panchromium $Version"

# 1. build venv
if ($Fresh -and (Test-Path $Venv)) { Remove-Item -Recurse -Force $Venv }
if (-not (Test-Path $Py)) {
    Write-Host "== making the build venv (once; takes a few minutes)"
    & py -3.13 -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "could not make the venv: is Python 3.13 installed? (py -0 lists them)" }
    & $Py -m pip install --upgrade pip
    & $Py -m pip install -r (Join-Path $Here "requirements-build.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
}

# 2. freeze. Windows wants the version as four numbers (0.1.0 -> 0.1.0.0) in the .exe's Properties.
New-Item -ItemType Directory -Force $Work | Out-Null
$n = ($Version -split '[^0-9]+' | Where-Object { $_ -ne "" } | Select-Object -First 4)
while ($n.Count -lt 4) { $n += "0" }
$tuple = ($n -join ", ")
@"
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($tuple), prodvers=($tuple)),
  kids=[StringFileInfo([StringTable('040904B0', [
    StringStruct('CompanyName', 'Panchromium'),
    StringStruct('FileDescription', 'Panchromium crystal structure viewer'),
    StringStruct('FileVersion', '$Version'),
    StringStruct('ProductName', 'Panchromium'),
    StringStruct('ProductVersion', '$Version'),
    StringStruct('OriginalFilename', 'Panchromium.exe'),
    StringStruct('LegalCopyright', 'MIT licence')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])]
)
"@ | Out-File -Encoding utf8 (Join-Path $Work "version_info.txt")

Write-Host "== freezing with PyInstaller (a few minutes)"
$env:PANCHROMIUM_CONSOLE = if ($Console) { "1" } else { "0" }
& $Py -m PyInstaller --noconfirm --clean --log-level WARN --distpath $Dist --workpath (Join-Path $Work "work") (Join-Path $Here "panchromium.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# 3. licences
Copy-Item (Join-Path $Root "LICENSE"), (Join-Path $Root "NOTICE") $App
& $Py (Join-Path $Here "collect_licenses.py") $App
if ($LASTEXITCODE -ne 0) { throw "collecting licences failed" }

$size = (Get-ChildItem -Recurse $App | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("== app folder: {0} ({1:N0} MB)" -f $App, $size)

# 4. portable zip (tar.exe comes with Windows 10/11 and is much faster than Compress-Archive)
if (-not $NoZip) {
    $zip = Join-Path $Dist "Panchromium-$Version-portable.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Write-Host "== zipping -> $zip"
    & "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $Dist Panchromium   # Windows' own tar, not Git's
    if ($LASTEXITCODE -ne 0) { throw "zip failed" }
}

# 5. installer
if (-not $NoInstaller) {
    $iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
              "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) {
        Write-Host "== Inno Setup not found, so no Setup.exe. Install it with:  winget install JRSoftware.InnoSetup"
    } else {
        Write-Host "== making the installer"
        & $iscc /Q "/DAppVersion=$Version" (Join-Path $Here "installer.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
    }
}

Write-Host "== done. Files in $Dist :"
Get-ChildItem $Dist -File | ForEach-Object { Write-Host ("   {0}  ({1:N0} MB)" -f $_.Name, ($_.Length / 1MB)) }
