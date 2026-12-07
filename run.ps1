param(
    [string]$HostAddr = $(if ($env:PARKSENSE_HOST) { $env:PARKSENSE_HOST } else { "127.0.0.1" }),
    [int]$Port = $(if ($env:PARKSENSE_PORT) { [int]$env:PARKSENSE_PORT } else { 8000 })
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = if (Test-Path ".venv\Scripts\python.exe") { (Resolve-Path ".venv\Scripts\python.exe").Path } else { "python" }

if ($HostAddr -ne "127.0.0.1" -and $HostAddr -ne "localhost" -and $env:PARKSENSE_ALLOW_LAN -ne "1") {
    Write-Error "Refusing non-loopback bind: set PARKSENSE_ALLOW_LAN=1 after creating an administrator."
    exit 2
}

New-Item -ItemType Directory -Force -Path "data\logs" | Out-Null
$env:PARKSENSE_ROOT = $Root

Write-Host "Starting ParkSense AI background worker..."
$Worker = Start-Process -FilePath $Py -ArgumentList "-m", "backend.parksense.jobs.worker" -PassThru -WindowStyle Hidden

try {
    Write-Host "Starting ParkSense AI web server on http://${HostAddr}:${Port}/"
    & $Py -m uvicorn backend.parksense.main:app --host $HostAddr --port $Port --proxy-headers
}
finally {
    if ($Worker -and -not $Worker.HasExited) {
        Write-Host "Stopping background worker..."
        Stop-Process -Id $Worker.Id -Force -ErrorAction SilentlyContinue
    }
}
