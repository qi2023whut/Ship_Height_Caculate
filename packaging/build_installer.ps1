param(
    [string]$Python = "D:\anaconda\envs\ship\python.exe",
    [string]$Version = "1.0.0",
    [string]$IsccPath = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$distPath = Join-Path $repoRoot "dist"
$buildPath = Join-Path $repoRoot "build"
$installerOutput = Join-Path $repoRoot "dist_installer"
$specPath = Join-Path $repoRoot "packaging\ShipHeight.spec"
$issPath = Join-Path $repoRoot "packaging\ShipHeight.iss"

Write-Host "==> Building PyInstaller bundle"

if (Test-Path $distPath) {
    Remove-Item -LiteralPath $distPath -Recurse -Force
}

if (Test-Path $buildPath) {
    Remove-Item -LiteralPath $buildPath -Recurse -Force
}

if (-not (Test-Path $installerOutput)) {
    New-Item -ItemType Directory -Path $installerOutput | Out-Null
}

& $Python -m PyInstaller --noconfirm $specPath

if (-not (Test-Path (Join-Path $distPath "ShipHeight\\ShipHeight.exe"))) {
    throw "PyInstaller build did not produce dist\\ShipHeight\\ShipHeight.exe"
}

if (-not $IsccPath) {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) {
        $IsccPath = $cmd.Source
    }
}

if (-not $IsccPath) {
    $knownIsccPaths = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )

    foreach ($path in $knownIsccPaths) {
        if (Test-Path $path) {
            $IsccPath = $path
            break
        }
    }
}

if (-not $IsccPath) {
    throw "Inno Setup compiler not found. Install Inno Setup or pass -IsccPath."
}

Write-Host "==> Building installer with Inno Setup"
& $IsccPath "/DMyAppVersion=$Version" $issPath

Write-Host "Done. Installer output:"
Get-ChildItem $installerOutput
