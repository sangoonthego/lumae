# Local CPU launch script for the canonical LUMAE Python inference backend (Windows PowerShell).
# Usage:
#   $env:MOMENT_DETR_ROOT = "path\to\moment_detr"
#   $env:MOMENT_DETR_CHECKPOINT = "path\to\M0_pretrained.ckpt"
#   .\backend\deployments\local\run_cpu.ps1

param(
    [string]$BindHost = $(if ($env:LUMAE_API_HOST) { $env:LUMAE_API_HOST } else { "127.0.0.1" }),
    [int]$Port = $(if ($env:LUMAE_API_PORT) { [int]$env:LUMAE_API_PORT } else { 8000 })
)

$ErrorActionPreference = "Stop"
if (-not $env:LUMAE_DEVICE) {
    $env:LUMAE_DEVICE = "cpu"
}

Write-Host "Starting LUMAE backend (device=$($env:LUMAE_DEVICE), host=$BindHost, port=$Port, workers=1)..."
python -m uvicorn backend.app.main:app --host $BindHost --port $Port --workers 1
