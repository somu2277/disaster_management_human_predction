<#
.SYNOPSIS
  Start (or stop) all four Disaster Response AI services locally without Docker.
.EXAMPLE
  .\scripts\run_all.ps1
  .\scripts\run_all.ps1 -Stop
#>
param(
  [switch]$Stop,
  [switch]$MockMode,
  [switch]$DamageMockMode,
  [switch]$SurvivorMockMode
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LogsDir = Join-Path $RepoRoot "logs"
$PidFile = Join-Path $LogsDir "service_pids.json"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

if ($Stop) {
  if (Test-Path $PidFile) {
    $pids = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($prop in $pids.PSObject.Properties) {
      $procId = [int]$prop.Value
      try {
        Stop-Process -Id $procId -Force -ErrorAction Stop
        Write-Host "Stopped $($prop.Name) (PID $procId)"
      } catch {
        Write-Host "$($prop.Name) (PID $procId) already stopped"
      }
    }
    Remove-Item -Force $PidFile -ErrorAction SilentlyContinue
  } else {
    Write-Host "No service_pids.json found."
  }
  exit 0
}

# Load .env if present
$envFile = Join-Path $RepoRoot ".env"
if (Test-Path $envFile) {
  Get-Content $envFile | ForEach-Object {
    if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
      [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
  }
}

if ($MockMode) {
  $env:MOCK_MODE = "true"
} elseif (-not $env:MOCK_MODE) {
  $env:MOCK_MODE = "false"
}
if ($DamageMockMode) {
  $env:DAMAGE_MOCK_MODE = "true"
}
if ($SurvivorMockMode) {
  $env:SURVIVOR_MOCK_MODE = "true"
}

$env:BUILDING_DETECTOR_WEIGHTS = Join-Path $RepoRoot "models\building_detector\best.pt"
$env:DAMAGE_CLASSIFIER_WEIGHTS = Join-Path $RepoRoot "models\damage_classifier\best.pt"
$env:DAMAGE_CLASS_NAMES_PATH = Join-Path $RepoRoot "models\damage_classifier\class_names.json"
$env:SURVIVOR_DETECTOR_WEIGHTS = Join-Path $RepoRoot "models\survivor_detector\best.pt"
$env:SURVIVOR_DETECTOR_CONFIG = Join-Path $RepoRoot "models\survivor_detector\config.json"
$env:DATABASE_URL = "sqlite:///$((Join-Path $RepoRoot 'data\gateway.db') -replace '\\','/')"
$env:UPLOAD_DIR = Join-Path $RepoRoot "data\uploads"
$env:DAMAGE_SERVICE_URL = "http://127.0.0.1:8001"
$env:SURVIVOR_SERVICE_URL = "http://127.0.0.1:8002"
$env:VITE_API_URL = "http://127.0.0.1:8000"

$dmgProc = Start-Process `
  -FilePath (Join-Path $RepoRoot "services\damage_service\.venv\Scripts\python.exe") `
  -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8001" `
  -WorkingDirectory (Join-Path $RepoRoot "services\damage_service") `
  -RedirectStandardOutput (Join-Path $LogsDir "damage_service.stdout.log") `
  -RedirectStandardError (Join-Path $LogsDir "damage_service.stderr.log") `
  -PassThru -WindowStyle Hidden

$survProc = Start-Process `
  -FilePath (Join-Path $RepoRoot "services\survivor_service\.venv\Scripts\python.exe") `
  -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8002" `
  -WorkingDirectory (Join-Path $RepoRoot "services\survivor_service") `
  -RedirectStandardOutput (Join-Path $LogsDir "survivor_service.stdout.log") `
  -RedirectStandardError (Join-Path $LogsDir "survivor_service.stderr.log") `
  -PassThru -WindowStyle Hidden

$gwProc = Start-Process `
  -FilePath (Join-Path $RepoRoot "services\gateway\.venv\Scripts\python.exe") `
  -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8000" `
  -WorkingDirectory (Join-Path $RepoRoot "services\gateway") `
  -RedirectStandardOutput (Join-Path $LogsDir "gateway.stdout.log") `
  -RedirectStandardError (Join-Path $LogsDir "gateway.stderr.log") `
  -PassThru -WindowStyle Hidden

$feProc = Start-Process `
  -FilePath "cmd.exe" `
  -ArgumentList "/c","npm run dev -- --host 127.0.0.1 --port 5173" `
  -WorkingDirectory (Join-Path $RepoRoot "frontend") `
  -RedirectStandardOutput (Join-Path $LogsDir "frontend.stdout.log") `
  -RedirectStandardError (Join-Path $LogsDir "frontend.stderr.log") `
  -PassThru -WindowStyle Hidden

$pidsMap = @{
  damage_service = $dmgProc.Id
  survivor_service = $survProc.Id
  gateway = $gwProc.Id
  frontend = $feProc.Id
}
$pidsMap | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host "Started services (MOCK_MODE=$($env:MOCK_MODE)):"
$pidsMap.GetEnumerator() | ForEach-Object { Write-Host "  $($_.Key): PID $($_.Value)" }

# Wait for gateway + downstream health
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Seconds 2
  try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 3
    if ($h.services.damage_service.status -eq "ok" -and $h.services.survivor_service.status -eq "ok") {
      $ready = $true
      Write-Host "All backend services healthy!"
      break
    }
  } catch {
  }
}

if (-not $ready) {
  Write-Warning "Timed out waiting for all services; check logs/ directory."
  exit 1
}

Write-Host "Dashboard URL : http://127.0.0.1:5173"
Write-Host "Gateway Health: http://127.0.0.1:8000/api/health"
Write-Host "To stop all   : .\scripts\run_all.ps1 -Stop"
