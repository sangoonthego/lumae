# LUMAE V5.2 Scope Extension — Environment Configuration & Developer Experience Dossier

- **Date:** 2026-12-04
- **Workspace:** `d:\DUT\Se07\CV\lumae` (`feat/ui_v1`, base commit `6d050ad`)
- **Scope:** Complete frontend & Python backend environment configuration, canonical Python dotenv loading and startup validation, lightweight `npm run doctor` preflight, convenient local/remote dev launchers (`dev`, `dev:backend`, `dev:full`), and verified live Next.js proxy → real CPU Moment-DETR + CLIP ViT-B/32 runtime connectivity.

---

## Independent Completion Statuses

| Status | Verdict | Evidence |
| --- | --- | --- |
| `ENVIRONMENT_TEMPLATES_READY` | **TRUE** | Sanitized `.env.example` (frontend/proxy) and `backend/.env.example` (Python backend) created with zero secrets or machine-specific paths; both un-ignored by `.gitignore:40:!.env.example`. |
| `LOCAL_CONFIGURATION_READY` | **TRUE** | Actual `.env.local` (Next.js proxy → `http://127.0.0.1:8000`) and `backend/.env` (verified local pinned CPU assets & SHA-256 digests) initialized and verified. Resolves `MODEL_UNAVAILABLE: Analysis backend is not configured` without bypassing validation or silently enabling mock mode. |
| `PREFLIGHT_VERIFIED` | **TRUE** | `npm run doctor` (`backend/scripts/doctor.py`) passed on real local config (`EXIT=0`) and caught missing config, invalid URLs, `NEXT_PUBLIC_*TOKEN` secret leaks, explicit CUDA-unavailable errors, non-local missing auth, and SHA-256 mismatches in automated tests. |
| `DEVELOPMENT_LAUNCHER_VERIFIED` | **TRUE** | `npm run dev:backend` (`backend/scripts/run_backend.py`) and `npm run dev:full` (`scripts/dev_launcher.mjs`) verified for config check, port-conflict fail-fast (`exit=2`), `/health` readiness wait, real CPU startup, and clean child-process-tree termination releasing all ports. |
| `PROXY_CONNECTIVITY_VERIFIED` | **TRUE** | Live `next start` server proxy (`/api/lumae/health`, `/api/lumae/model`, `/api/lumae/analyze`) connected cleanly to live `backend.app.main:app` (`200` on all 3 endpoints, real Moment-DETR + CLIP inference in `3114 ms` cold CPU). |
| `REAL_CPU_RUNTIME_READY` | **TRUE** | Real `M0_pretrained.ckpt` (SHA-256 `ad5facec...`) + pinned Moment-DETR (`b7e553ac`) + pinned custom CLIP ViT-B/32 (`40d36571...`) booted via `run_backend.py` using `backend/.env` (`device="cpu"`, `ready=true`), executed real cold + warm cached inference (`decode_visual_invocations=1`, `hits=1`, `misses=1`). |
| `SECRETS_PROTECTED` | **TRUE** | `.env.local` and `backend/.env` confirmed git-ignored (`git check-ignore`), production `.next/static/**/*.js` scan reported `[]` (0 leaks of `LUMAE_API_TOKEN`, `LUMAE_PROXY_CLIENT_TOKEN`, `127.0.0.1:8000`, `LUMAE_FEATURE_CACHE_*`), and `doctor.py` never prints secret values. |
| `REMOTE_CONFIGURATION_READY` | **TRUE (CONFIG VERIFIED / LIVE COLAB PENDING)** | Switching to remote Colab GPU requires only setting `LUMAE_API_BASE_URL` + `LUMAE_API_TOKEN` in `.env.local` (zero code changes); `doctor.py` and `dev_launcher.mjs` verified remote-target handling (skipping redundant local backend & local checkpoints). Live Colab HTTPS tunnel deployment remains pending external Colab execution. |

---

## 1. Environment Separation & Configuration Precedence

| Layer | Template (Tracked) | Local File (Git-Ignored) | Canonical Loader |
| --- | --- | --- | --- |
| Frontend & Next.js Server Proxy | `.env.example` | `.env.local` | Next.js built-in `.env.local` loading (`src/lib/lumaeApi.ts` + `src/lib/serverProxy.ts`) |
| Python Inference Backend | `backend/.env.example` | `backend/.env` | `backend/app/config.py:load_backend_env()` (zero-dependency, explicit, process env always wins) |

- **Precedence Rule:** Process environment variables always override `.env` / `.env.local`. Setting `LUMAE_DISABLE_DOTENV=1` disables `backend/.env` loading for isolated tests.
- **Default Real-Inference Transport:** Next.js same-origin server proxy (`NEXT_PUBLIC_LUMAE_USE_PROXY=true`, `LUMAE_API_BASE_URL=http://127.0.0.1:8000`), keeping `LUMAE_API_BASE_URL` and `LUMAE_API_TOKEN` out of browser JavaScript bundles.
- **Explicit Mock Mode Preserved:** `NEXT_PUBLIC_LUMAE_USE_MOCK=false` by default; switching to Demo Data Mode remains strictly explicit and never triggers silently on backend failure.

---

## 2. Switching Between Local CPU, Local CUDA, and Remote Colab GPU (Zero Code Changes)

### Profile A — Local CPU (Active Verified Local Configuration)
- `.env.local`: `NEXT_PUBLIC_LUMAE_USE_PROXY=true`, `NEXT_PUBLIC_LUMAE_USE_MOCK=false`, `LUMAE_API_BASE_URL=http://127.0.0.1:8000`, `LUMAE_API_TOKEN=`
- `backend/.env`: `LUMAE_RUNTIME_MODE=pinned`, `LUMAE_DEVICE=cpu`, `LUMAE_API_HOST=127.0.0.1`, `LUMAE_API_PORT=8000`, verified local `MOMENT_DETR_ROOT`, `MOMENT_DETR_CHECKPOINT`, `LUMAE_CLIP_SOURCE_ROOT`, and `LUMAE_CLIP_WEIGHTS_PATH`.
- Launch: `npm run doctor` → `npm run dev:full` (or `npm run dev:backend` + `npm run dev` in two terminals).

### Profile B — Local CUDA GPU (On a CUDA-Capable Host)
- Edit `backend/.env` only: set `LUMAE_DEVICE=cuda` (or `cuda:0`).
- If CUDA is unavailable, `resolve_runtime_device()` fails fast with `RuntimeError` instead of silently falling back to CPU.

### Profile C — Remote GPU / Google Colab Tunnel
- Start the authenticated FastAPI server via `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` Steps 9–11 (`LUMAE_API_TOKEN` entered interactively via `getpass`, `LUMAE_RUNTIME_MODE=official`, `LUMAE_DEVICE=cuda`).
- Edit `.env.local` only:
  ```dotenv
  NEXT_PUBLIC_LUMAE_USE_PROXY=true
  NEXT_PUBLIC_LUMAE_USE_MOCK=false
  LUMAE_API_BASE_URL=https://<your-remote-backend-url>
  LUMAE_API_TOKEN=<same-token-as-colab>
  ```
- Run `npm run doctor` (automatically detects remote target and skips local checkpoint requirement) → `npm run dev` (or `npm run dev:full`, which skips starting a redundant local Python backend).

---

## 3. Developer Commands

| Command | Implementation | Behavior |
| --- | --- | --- |
| `npm run doctor` | `python backend/scripts/doctor.py` | Checks `.env.local`, secret hygiene, `.gitignore`, `backend/.env`, PyTorch/CUDA/device, `ffmpeg`/`ffprobe`, checkpoint & CLIP SHA-256, and ports `3000`/`8000`. Supports `--json` and `--no-hash-check`. |
| `npm run dev` | `next dev` | Frontend-only development server on port `3000`. |
| `npm run dev:backend` | `python backend/scripts/run_backend.py` | Loads `backend/.env`, validates config & port availability, resolves canonical ASGI target (`backend.app.main:app` or fallback `backend.colab.lumae_api:app`), and runs single-worker `uvicorn`. |
| `npm run dev:full` | `node scripts/dev_launcher.mjs full` | Zero-dependency launcher: checks ports, starts local Python backend (or skips if remote target configured), waits for `/health` readiness, starts `next dev`, and terminates all owned child process trees cleanly on `SIGINT`/`SIGTERM`/exit. |

---

## 4. Verification Evidence Summary

| Check | Result | Details |
| --- | --- | --- |
| `ruff check --no-cache` (all modified/new Python files) | **PASS (`0`)** | `config.py`, `main.py`, `moment_detr.py`, `runtime.py`, `doctor.py`, `run_backend.py`, `test_env_and_dx.py`, `lumae_api.py` |
| `python -m pytest backend/tests/test_env_and_dx.py backend/colab -p no:cacheprovider -v` | **PASS (`21/21`)** | Dotenv precedence, doctor errors/remote mode, explicit CUDA failure, auth fail-closed, SHA-256 mismatch, port conflict, live real-CPU backend startup + inference + cache hit + shutdown, plus all 16 V4/V5 backend tests |
| Live Next.js proxy → live Python backend (`verify_proxy_and_launcher_v52.mjs`) | **PASS (`0`)** | Port conflict exit `2`; `/api/lumae/health` `200` (`ready=true, device="cpu"`); `/api/lumae/model` `200`; `/api/lumae/analyze` `200` (`3114 ms`, real Moment-DETR Top-1 `[16.36s, 26.00s]`, 13 saliency scores); ports released after shutdown |
| `npm run lint` / `npm run typecheck` / `npm run test` / `npm run build` | **PASS (`0`)** | `12/12` frontend tests; production Next.js build clean with `.env.local` present |
| `npm run doctor` | **PASS (`0`)** | Verified real local `.env.local`, `backend/.env`, SHA-256 of `M0_pretrained.ckpt` & `ViT-B-32.pt`, and `.gitignore` |
| `.next/static/**/*.js` secret scan | **PASS (`0` leaks)** | Zero occurrences of `LUMAE_API_TOKEN`, `LUMAE_PROXY_CLIENT_TOKEN`, `127.0.0.1:8000`, `LUMAE_FEATURE_CACHE_` |
| `git check-ignore -v .env.local backend/.env` | **PASS (`0`)** | Both ignored by `.gitignore:39:.env*`; templates un-ignored by `.gitignore:40:!.env.example` |
| Protected `SHA256SUMS.txt` manifests | **PASS** | `d1500_test378_ai_v1` `31/31`, `d1500_test300_ai_v1` `20/20`, `d1500_split_freeze_20261110_01` `8/8` |

## 5. Unresolved External Blockers (Reported Honestly)

- **No Local CUDA GPU (`torch 2.8.0+cpu`, `cuda=False`):** Local GPU startup (`LUMAE_DEVICE=cuda`) was verified to fail closed explicitly; live CUDA runtime execution and remote Colab HTTPS tunnel smoke testing require a CUDA host or Google Colab GPU session.
