# hsg - pull latest, rebuild if needed, then serve the dashboard.
# Usage: hsg [-Port 8080] [-Model default] [-NoPull] [-NoOpen]
param(
    [int]$Port = 8080,
    [string]$Model = "default",
    [switch]$NoPull,
    [switch]$NoOpen
)

$Repo   = Split-Path -Parent $PSScriptRoot
# Cargo honours CARGO_TARGET_DIR when it is set, so the release binary lands
# there instead of $Repo\target; resolve the same way before checking for it.
if ($env:CARGO_TARGET_DIR) {
    $Exe = Join-Path $env:CARGO_TARGET_DIR "release\hsg-engine.exe"
} else {
    $Exe = Join-Path $Repo "target\release\hsg-engine.exe"
}
$Models = Join-Path $Repo "models"
$Url    = "http://127.0.0.1:$Port"

function Test-HsgPort([int]$p) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect("127.0.0.1", $p, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne(300)) { return $false }
        $client.EndConnect($iar)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Get-HsgPid([int]$p) {
    try {
        $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction Stop | Select-Object -First 1
        if ($c) { return [int]$c.OwningProcess }
    } catch { }
    return 0
}

function Test-IsHsg([int]$p) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$p/api/status" -TimeoutSec 2
        return ($r.Content -match '"bits"' -and $r.Content -match '"nodes"')
    } catch { return $false }
}

$updated = $false
if (-not $NoPull -and (Test-Path (Join-Path $Repo ".git"))) {
    Push-Location $Repo
    try {
        $before = (& git rev-parse HEAD 2>$null | Out-String).Trim()
        $pull   = (& git pull --ff-only 2>&1 | Out-String).Trim()
        $after  = (& git rev-parse HEAD 2>$null | Out-String).Trim()
        if ($before -and $after -and $before -ne $after) {
            $updated = $true
            Write-Host "hsg: updated $($before.Substring(0,7)) -> $($after.Substring(0,7))"
        } else {
            Write-Host "hsg: up to date"
        }
        if ($pull -match "fatal|error:|conflict") { Write-Host "hsg: pull said: $pull" }
    } catch {
        Write-Host "hsg: pull skipped"
    } finally {
        Pop-Location
    }
}

if (Test-HsgPort $Port) {
    if (-not (Test-IsHsg $Port)) {
        Write-Host "hsg: port $Port is in use by something else"
        exit 1
    }
    if (-not $updated) {
        Write-Host "hsg: already serving at $Url"
        if (-not $NoOpen) { Start-Process $Url }
        return
    }
    $old = Get-HsgPid $Port
    if ($old -gt 0) {
        Write-Host "hsg: restarting server (pid $old) to pick up the update"
        Stop-Process -Id $old -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 500
    }
}

Push-Location $Repo
try {
    & cargo build --release --quiet
    $built = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($built -ne 0 -or -not (Test-Path $Exe)) {
    Write-Host "hsg: build failed"
    exit 1
}

New-Item -ItemType Directory -Force -Path $Models | Out-Null
Write-Host "hsg: serving $Url  (Ctrl+C to stop)"
if (-not $NoOpen) {
    Start-Process powershell -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-Command", "Start-Sleep -Milliseconds 1500; Start-Process '$Url'"
    ) | Out-Null
}
& $Exe --serve --port $Port --models-dir $Models --model $Model
