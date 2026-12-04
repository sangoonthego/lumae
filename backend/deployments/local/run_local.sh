#!/usr/bin/env bash
# Local CPU / GPU or Remote GPU launch script for the canonical LUMAE inference backend.
# Usage:
#   MOMENT_DETR_ROOT=/path/to/moment_detr \
#   MOMENT_DETR_CHECKPOINT=/path/to/M0_pretrained.ckpt \
#   LUMAE_DEVICE=cpu \
#   ./backend/deployments/local/run_local.sh

set -euo pipefail

HOST="${LUMAE_API_HOST:-127.0.0.1}"
PORT="${LUMAE_API_PORT:-8000}"
DEVICE="${LUMAE_DEVICE:-auto}"

export LUMAE_API_HOST="${HOST}"
export LUMAE_API_PORT="${PORT}"
export LUMAE_DEVICE="${DEVICE}"

if [[ "${HOST}" != "127.0.0.1" && "${HOST}" != "localhost" && "${HOST}" != "::1" && -z "${LUMAE_API_TOKEN:-}" ]]; then
  echo "ERROR: LUMAE_API_TOKEN must be set when binding to non-loopback host ${HOST}." >&2
  exit 1
fi

echo "Starting LUMAE backend (device=${LUMAE_DEVICE}, host=${HOST}, port=${PORT}, workers=1)..."
exec python -m uvicorn backend.app.main:app --host "${HOST}" --port "${PORT}" --workers 1
