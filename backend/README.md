# LUMAE Python Inference Backend (`backend/`)

Environment-independent, modular FastAPI inference backend for natural-language temporal video grounding (Moment-DETR + CLIP ViT-B/32, API schema `1.0`).

The same backend source (`backend.app.main:app`) runs on **local CPU**, **local CUDA GPU**, **Google Colab GPU**, and **remote GPU servers** without Colab-specific coupling in application code.

---

## 1. Architecture Overview

The backend follows a pragmatic layered modular monolith (`backend/app/`):

- **`backend/app/main.py`** — Composition root (`create_app()`, FastAPI lifespan, single canonical `app` and `runtime` per process).
- **`backend/app/config.py`** — Canonical environment parsing, optional `backend/.env` loading, path resolution, and startup validation (no hardcoded `/content/` or Windows drive defaults).
- **`backend/app/errors.py`** & **`backend/app/manifest.py`** — Framework-independent `ApiFailure` domain exception and package-safe frozen model manifest loader (`backend/manifests/model_manifest.json`).
- **`backend/app/api/`** — HTTP transport layer:
  - `routes.py` (`GET /health`, `GET /api/v1/model`, `GET /api/v1/diagnostics`, `POST /api/v1/analyze`)
  - `middleware.py` (`MaxRequestBodyMiddleware` enforcing ingress and streaming `413` limits)
  - `security.py` (Bearer / `X-LUMAE-API-Key` authentication and non-reversible `auth_scope_id` derivation)
  - `validation.py` (query JSON and MP4 upload validation)
  - `errors.py` (API v1 error serialization and FastAPI exception handlers)
- **`backend/app/services/`** — Application orchestration (`analysis.py`) and schema `1.0` prediction adaptation & heuristic interpretation (`predictions.py`).
- **`backend/app/inference/`** — Framework-free ML runtime:
  - `runtime.py` (`ModelRuntime`: single-worker `ThreadPoolExecutor(max_workers=1)`, bounded queue, timeout health degradation/recovery, temp-file cleanup ownership)
  - `moment_detr.py` (SHA-256 verified, `weights_only=True` + `safe_globals([argparse.Namespace])` Moment-DETR loader with explicit `.eval()` on Moment-DETR and CLIP)
  - `adapter.py` (`CachedMomentDETRAdapter`: separates query-independent visual encoding from query-dependent grounding)
  - `feature_cache.py` (V5 bounded LRU + monotonic TTL + byte-capped + auth-scoped CPU `float32` visual feature cache)
- **`backend/app/infrastructure/`** — `checkpoint.py` (SHA-256), `device.py` (explicit `auto`/`cpu`/`cuda` selection with no silent GPU-to-CPU fallback), and `video.py` (`ffprobe`, `ffmpeg` decoding, stale temp-file cleanup).
- **`backend/manifests/model_manifest.json`** — Frozen schema `1.0` baseline manifest (`moment-detr-clip-baseline`, `QVHighlights`).
- **`backend/scripts/`** — Developer CLIs (`doctor.py`, `run_backend.py`, `profile_runtime.py`, `benchmark_v5.py`).
- **`backend/deployments/`** — Environment-specific launchers (`local/`, `colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb`).
- **`backend/colab/`** — Minimal zero-duplication compatibility shim (`lumae_api.py`) and preserved historical V4.1/V5 Colab notebooks.

Dependency direction is strictly acyclic (`api → services → inference → infrastructure → config/errors/manifest`); `inference/`, `services/`, and `infrastructure/` have zero FastAPI imports.

---

## 2. Dependencies & Installation

Root [`pyproject.toml`](../pyproject.toml) is the canonical dependency declaration. [`backend/requirements.txt`](requirements.txt) mirrors `[project.optional-dependencies].serving`:

```bash
# Thin FastAPI serving layer (from repo root)
pip install -e ".[serving]"
# Or directly from requirements.txt:
pip install -r backend/requirements.txt

# Contract, cache, and architecture tests
pip install -e ".[dev]"
```

Real Moment-DETR inference additionally requires:
- Pinned upstream `jayleicn/moment_detr` checkout (`b7e553ac3b0c898ee6b85e03ee507c064eab89ca`).
- PyTorch, NumPy, `ftfy`, `regex`, `easydict`, `ffmpeg-python`, `tqdm`.
- System `ffmpeg` and `ffprobe` on `PATH` (`ffprobe -version`).

---

## 3. Configuration & Checkpoint Security

Copy `backend/.env.example` to `backend/.env` (git-ignored) or export environment variables directly.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MOMENT_DETR_ROOT` | *(unset)* | Path to pinned Moment-DETR checkout (`b7e553ac`) |
| `MOMENT_DETR_CHECKPOINT` | `<root>/run_on_video/moment_detr_ckpt/model_best.ckpt` | Path to trusted checkpoint (`M0_pretrained.ckpt`) |
| `LUMAE_CHECKPOINT_SHA256` | `ad5facec...0edbf` | Required 64-hex SHA-256 digest verified **before** `torch.load` |
| `LUMAE_RUNTIME_MODE` | `auto` | `auto`, `pinned`, or `official` |
| `LUMAE_CLIP_SOURCE_ROOT` | *(unset)* | Required in `pinned` mode for custom `run_on_video/clip` |
| `LUMAE_CLIP_WEIGHTS_PATH` | *(unset)* | Optional offline `ViT-B-32.pt` path (required in `pinned` mode) |
| `LUMAE_DEVICE` | `auto` | `auto`, `cpu`, or `cuda[:index]` (explicit `cuda` never silently falls back to CPU) |
| `LUMAE_API_HOST` / `LUMAE_API_PORT` | `127.0.0.1` / `8000` | Server bind host and port |
| `LUMAE_API_TOKEN` | *(unset)* | Bearer / `X-LUMAE-API-Key` token (mandatory for non-loopback hosts) |
| `LUMAE_REQUIRE_AUTH` | `false` | Require auth even on loopback (`127.0.0.1`) |
| `LUMAE_REQUIRE_AUTH_ALL` | `false` | Also require auth on `GET /api/v1/model` |
| `LUMAE_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated CORS origins |
| `LUMAE_MAX_UPLOAD_BYTES` | `157286400` (150 MiB) | Max MP4 upload size (ingress + streaming `413`) |
| `LUMAE_MAX_QUERIES` / `LUMAE_MAX_QUERY_CHARS` | `16` / `512` | Per-request query count and length limits |
| `LUMAE_MAX_WAITING_REQUESTS` | `2` | Bounded queue behind active worker (`429` when saturated) |
| `LUMAE_INFERENCE_TIMEOUT_SECONDS` | `180` | Inference wait limit (`504` + `/health` `503` until worker exits) |
| `LUMAE_FEATURE_CACHE_ENABLED` | `true` | Toggle V5 bounded CPU `float32` visual feature cache |
| `LUMAE_FEATURE_CACHE_MAX_ENTRIES` | `64` | Maximum cached video feature entries |
| `LUMAE_FEATURE_CACHE_MAX_BYTES` | `67108864` (64 MiB) | Maximum accounted feature tensor payload bytes |
| `LUMAE_FEATURE_CACHE_TTL_S` | `1800` | Monotonic TTL expiration in seconds |

**Safe Deserialization Guarantee:** `backend/app/inference/moment_detr.py` verifies the checkpoint SHA-256 before deserialization and enforces `torch.load(..., weights_only=True)` with `torch.serialization.safe_globals([argparse.Namespace])`. It **never** silently downgrades to `weights_only=False`.

---

## 4. Running the Backend

Always run with **`--workers 1`** so the single model instance, serialized worker executor, and bounded feature cache remain process-consistent.

### Canonical ASGI Command (CPU, Local GPU, or Remote GPU)

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Convenience Launchers (loads `backend/.env` + port check)

```bash
# Backend only
python -m backend.scripts.run_backend
# Or via npm scripts from repo root:
npm run doctor
npm run dev:backend
npm run dev:full
```

- **Local CPU:** Set `LUMAE_DEVICE=cpu`. See `backend/deployments/local/run_cpu.ps1` or `backend/deployments/local/run_local.sh`.
- **Local GPU:** Set `LUMAE_DEVICE=cuda`. If CUDA is unavailable, startup fails degraded (`GET /health` → HTTP `503`) rather than silently falling back to CPU.
- **Colab GPU Verification:** Use `backend/deployments/colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb` (with interactive `getpass` token entry).
- **Remote GPU Server:** Bind `0.0.0.0` only with a strong `LUMAE_API_TOKEN` configured; otherwise requests fail closed with HTTP `503 AUTH_MISCONFIGURED`.

---

## 5. Frontend Integration & Authentication

The production topology preserves the Next.js server-side BFF proxy:

`Browser → Next.js BFF (/api/lumae/*) → FastAPI (backend.app.main:app /api/v1/*) → AI Runtime`

Configure server-only `.env.local` in the repository root so `LUMAE_API_TOKEN` is **never** bundled into browser JS:

```bash
NEXT_PUBLIC_LUMAE_USE_PROXY=true
NEXT_PUBLIC_LUMAE_USE_MOCK=false
LUMAE_API_BASE_URL=http://127.0.0.1:8000
LUMAE_API_TOKEN=<matching token when auth is enabled>
```

---

## 6. Validation, Testing & Profiling

From the repository root:

```bash
# Bytecode compile & lint
python -m compileall -q backend
ruff check --no-cache backend

# Full backend contract, cache, architecture, DX, and real-CPU parity suite
python -m pytest backend/tests -p no:cacheprovider -q

# Stage-instrumented profiler CLI
python -m backend.scripts.profile_runtime --mode pinned --device cpu --warmup 1 --repeats 3

# Interleaved V5/V5.2 numerical parity & cache benchmark CLI
python -m backend.scripts.benchmark_v5 --mode pinned --device cpu --warmup 2 --repeats 5
```

---

## 7. Current Verification Scope & Limitations

- **Verified Locally (CPU):** Real `M0_pretrained.ckpt` + pinned Moment-DETR (`b7e553ac`) + pinned custom CLIP ViT-B/32 (`ViT-B-32.pt`) inference, exact `0.0`-diff numerical parity across uncached / cold / warm cache, live authenticated `uvicorn backend.app.main:app` HTTP integration, and frontend `src/lib/lumaeApi.ts` contract decoding.
- **Not Yet Verified (External Blocker — No Local CUDA GPU):** Live CUDA GPU latency, peak GPU VRAM, GPU numerical parity, and remote Colab HTTPS tunnel browser-to-GPU round-trips remain **NOT VERIFIED** until `backend/deployments/colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb` is executed on a Colab GPU runtime.
- **Model Scope:** Serving metadata remains the verified `moment-detr-clip-baseline` (`QVHighlights`) M0 baseline. Fine-tuned D1500 Moment-DETR and UniVTG serving remain future V7 work.
