# install-hsg - put an `hsg` command on your PATH that runs scripts\hsg.ps1.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install-hsg.ps1
param(
    [string]$Repo = (Split-Path -Parent $PSScriptRoot),
    [string]$BinDir = ""
)

$Repo = (Resolve-Path $Repo).Path
$Launcher = Join-Path $Repo "scripts\hsg.ps1"
if (-not (Test-Path $Launcher)) {
    Write-Host "install-hsg: missing $Launcher"
    exit 1
}

# Pick a directory that is already on PATH so no environment edits are needed.
# .cargo\bin first: it is on PATH in existing shells, unlike a freshly added dir.
if (-not $BinDir) {
    $onPath = ([Environment]::GetEnvironmentVariable('Path', 'User') -split ';') +
              ([Environment]::GetEnvironmentVariable('Path', 'Machine') -split ';')
    foreach ($cand in @("$env:USERPROFILE\.cargo\bin", "$env:USERPROFILE\bin", $env:USERPROFILE)) {
        if ($cand -and ($onPath -contains $cand) -and (Test-Path $cand)) { $BinDir = $cand; break }
    }
    if (-not $BinDir) { $BinDir = "$env:USERPROFILE\bin" }
}
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

# Drop stale shims from other candidate locations so only one hsg resolves.
foreach ($cand in @("$env:USERPROFILE\.cargo\bin", "$env:USERPROFILE\bin", $env:USERPROFILE)) {
    $old = Join-Path $cand "hsg.cmd"
    if ((Test-Path $old) -and ($old -ne (Join-Path $BinDir "hsg.cmd"))) {
        if ((Get-Content $old -Raw -ErrorAction SilentlyContinue) -match "hsg\.ps1") {
            Remove-Item $old -Force -ErrorAction SilentlyContinue
            Write-Host "install-hsg: removed stale $old"
        }
    }
}

$shim = Join-Path $BinDir "hsg.cmd"
$body = @"
@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "$Launcher" %*
"@
Set-Content -Path $shim -Value $body -Encoding ASCII

# If we had to invent a bin dir, make sure it is on the user PATH.
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($userPath -split ';') -notcontains $BinDir) {
    [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ';' + $BinDir), 'User')
    Write-Host "install-hsg: added $BinDir to your user PATH (open a new terminal)"
}

Write-Host "install-hsg: wrote $shim"
Write-Host "install-hsg: run:  hsg            (serves http://127.0.0.1:8080)"
Write-Host "                 hsg -Port 8099  (different port)"
Write-Host "                 hsg -NoPull     (skip git pull)"
