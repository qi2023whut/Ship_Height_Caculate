param(
    [string]$Python = "python",
    [string]$Version = "1.0.0",
    [string]$IsccPath = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

# 每次使用独立目录，避免重新打包时删除已有发布包或运行产生的数据库。
$buildPath = Join-Path $repoRoot ("build\installer-" + [guid]::NewGuid().ToString("N"))
$distPath = Join-Path $buildPath "dist"
$bundlePath = Join-Path $distPath "ShipHeight"
$installerOutput = Join-Path $repoRoot "dist_installer"
$specPath = Join-Path $repoRoot "packaging\ShipHeight.spec"
$issPath = Join-Path $repoRoot "packaging\ShipHeight.iss"

Write-Host "==> Building PyInstaller bundle"

if (-not (Test-Path $installerOutput)) {
    New-Item -ItemType Directory -Path $installerOutput | Out-Null
}

& $Python -m PyInstaller --distpath $distPath --workpath $buildPath $specPath
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

if (-not (Test-Path (Join-Path $distPath "ShipHeight\\ShipHeight.exe"))) {
    throw "PyInstaller build did not produce dist\\ShipHeight\\ShipHeight.exe"
}

Write-Host "==> Checking charts in the frozen executable"
$chartCheck = Start-Process -FilePath (Join-Path $bundlePath "ShipHeight.exe") -ArgumentList '--chart-smoke-test' -WindowStyle Hidden -PassThru
if (-not $chartCheck.WaitForExit(120000)) {
    $chartCheck.Kill()
    throw "Frozen chart check timed out."
}
if ($chartCheck.ExitCode -ne 0) {
    throw "Frozen chart check failed ($($chartCheck.ExitCode)); inspect DataBase/logs/charts.log."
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
& $IsccPath "/DMyAppVersion=$Version" "/DMySourceDir=$bundlePath" $issPath
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }

Write-Host "Done. Installer output:"
Get-ChildItem $installerOutput
