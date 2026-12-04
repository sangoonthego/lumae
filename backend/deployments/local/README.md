# Local & Remote Server Deployment Guide

The canonical LUMAE FastAPI inference application (`backend.app.main:app`) is environment-independent and runs identically on local CPU, local GPU, Google Colab GPU, or remote GPU servers.

## 1. Local CPU

```bash
export MOMENT_DETR_ROOT=/path/to/moment_detr
export MOMENT_DETR_CHECKPOINT=/path/to/M0_pretrained.ckpt
export LUMAE_CHECKPOINT_SHA256=ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf
export LUMAE_DEVICE=cpu
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

On Windows PowerShell, you may also run `.\backend\deployments\local\run_cpu.ps1`.

## 2. Local GPU (CUDA)

```bash
export MOMENT_DETR_ROOT=/path/to/moment_detr
export MOMENT_DETR_CHECKPOINT=/path/to/M0_pretrained.ckpt
export LUMAE_CHECKPOINT_SHA256=ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf
export LUMAE_DEVICE=cuda
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Setting `LUMAE_DEVICE=cuda` enforces strict CUDA availability; startup fails degraded (`GET /health` returns HTTP `503`) rather than silently falling back to CPU.

## 3. Remote GPU Server

1. Keep `--workers 1` (single model singleton and serialized GPU worker executor).
2. Always configure a strong `LUMAE_API_TOKEN` before binding `LUMAE_API_HOST=0.0.0.0` (unauthenticated non-loopback requests fail closed with HTTP `503 AUTH_MISCONFIGURED`).
3. Configure exact allowed frontend origins via `LUMAE_ALLOWED_ORIGINS` or front the server with the Next.js server-side BFF proxy (`NEXT_PUBLIC_LUMAE_USE_PROXY=true`, `LUMAE_API_BASE_URL`, `LUMAE_API_TOKEN`).
4. Graceful shutdown (`SIGTERM` / `SIGINT`) invokes FastAPI lifespan shutdown, clearing the visual feature cache and shutting down the worker executor cleanly.
