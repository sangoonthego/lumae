# LUMAE V5.2 — Backend Architecture Consolidation & Safe Migration Ledger

- **Execution Date:** 2026-12-04
- **Workspace:** `d:\DUT\Se07\CV\lumae` (`feat/ui_v1`, base commit `6d050ad` + clean V5 working-tree handoff)
- **Current Stage:** Stage D1 — Pure Core & Infrastructure Extraction (Stage D0 Baseline Complete)
- **V5 Overlap Status:** `RESOLVED` — At start of V5.2 (17:51:22), an active V5 worker was still executing `benchmark_v5.py` (PID 21024), creating `LUMAE_V5_Colab_Runtime_Optimization.ipynb` & `colab_v5_asset_manifest.json`, and running final validation (PID 18736). Per Decision E, all edits were held until V5 finished writing `docs/engineering/lumae_v5_ledger.md` (17:56:57) and `docs/engineering/lumae_runtime_optimization_v5.md` (17:56:47) with zero remaining active V5 processes.

---

## Stage D0 Baseline Evidence

- **Git Base:** `6d050ad` (`feat/ui_v1`), with uncommitted V5 changes preserved as our migration input (`M .env.example`, `M backend/colab/lumae_api.py`, `?? backend/colab/{feature_cache,runtime_adapter,benchmark_v5,test_feature_cache}.py`, `?? backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb`, `?? docs/engineering/{colab_v5_asset_manifest.json,lumae_v5_ledger.md,lumae_runtime_optimization_v5.md}`, `?? docs/engineering/v5_benchmarks/`).
- **Routes Captured:** `/health` (`GET`), `/api/v1/model` (`GET`), `/api/v1/diagnostics` (`GET`), `/api/v1/analyze` (`POST`), plus FastAPI OpenAPI docs routes. Snapshot saved in scratch (`d0_baseline_openapi.json`).
- **Model Manifest Identity:** `moment-detr-clip-baseline` (`stage: baseline`, `QVHighlights`, `temporal_resolution_seconds: 2`, `max_video_duration_seconds: 150`, `MR_R1_0_5: 53.23`).
- **Baseline Tests:** `python -m pytest backend/colab -p no:cacheprovider -q` → **16 passed in 11.60s** (exit `0`, including real-CPU `0.0`-diff numerical parity test).
- **Baseline Lint:** `ruff check --no-cache backend/colab` → `0` errors on all `.py` files; `8` pre-existing `E401`/`F811` notices in historical `.ipynb` notebooks.
- **Protected Assets Verified Pre-Migration:** `d1500_test378_ai_v1` `31/31 OK`, `d1500_test300_ai_v1` `20/20 OK`, `d1500_split_freeze_20261110_01` `8/8 OK`.

---

## Architecture Decision (Option B — Pragmatic Layered Modular Monolith)

Selected **Option B** over Option A (minimal relocation keeping 989-LOC monolith) and Option C (heavy Clean Architecture ports/adapters boilerplate):

- `backend/app/config.py`, `errors.py`, `manifest.py` — pure configuration, domain error representation, and frozen model manifest loader (zero FastAPI imports, no hardcoded Colab `/content/` requirement).
- `backend/app/infrastructure/` — `checkpoint.py`, `device.py`, `video.py` (SHA-256 verification, explicit `cpu`/`cuda`/`auto` device resolution with no silent CUDA fallback, `ffprobe`/`ffmpeg` decoding, temp-file hygiene).
- `backend/app/inference/` — `feature_cache.py`, `moment_detr.py`, `adapter.py`, `runtime.py` (V5 bounded cache, safe `weights_only=True` loader with `.eval()`, `CachedMomentDETRAdapter`, single-worker `ModelRuntime`; zero FastAPI imports).
- `backend/app/services/` — `predictions.py`, `analysis.py` (schema 1.0 adaptation, heuristic interpretation, analysis workflow orchestration).
- `backend/app/api/` — `errors.py`, `middleware.py`, `security.py`, `validation.py`, `routes.py` (HTTP transport, streaming 413 guard, auth scope derivation, query/upload validation, FastAPI router).
- `backend/app/main.py` — composition root (`create_app()`, lifespan, single canonical `app` & `runtime` per process).
- `backend/manifests/model_manifest.json`, `backend/scripts/`, `backend/tests/`, `backend/deployments/{local,colab}/`, `backend/requirements.txt`, `backend/.env.example`, `backend/README.md`.
- `backend/colab/` — preserves sealed historical V4.1 & V5 notebooks untouched; retains minimal zero-duplication `backend/colab/lumae_api.py` compatibility shim pointing to the single canonical `backend.app.main:app` and `runtime`.

---

## Migration Progress

- [x] Stage D0: Baseline OpenAPI, pytest (`16/16`), protected SHA-256 manifests (`31/31`, `20/20`, `8/8`), V5 handoff confirmed.
- [ ] Stage D1: Pure core (`config`, `errors`, `manifest`, `infrastructure/{checkpoint,device,video}`).
- [ ] Stage D2: Inference runtime (`feature_cache`, `moment_detr`, `adapter`, `runtime`).
- [ ] Stage D3–D4: Services (`predictions`, `analysis`), API (`errors`, `middleware`, `security`, `validation`, `routes`), and canonical `backend.app.main:app`.
- [ ] Stage D5: Tests (`backend/tests/`), scripts (`backend/scripts/`), packaging (`pyproject.toml`, `backend/requirements.txt`), deployments (`local/`, `colab/`), active references.
- [ ] Stage D6: Legacy path retirement & zero-duplication compatibility shim.
- [ ] Phase I–J: Regression, real CPU parity, live HTTP integration, frontend checks, quality gates, final docs.

---

## V5.2 Scope Extension — Environment Configuration & Developer Experience

- **Extension Date:** 2026-12-04
- **Root Cause Resolved:** `.env.local` and `backend/.env` did not exist, leaving `NEXT_PUBLIC_LUMAE_USE_PROXY` and `LUMAE_API_BASE_URL` unset (causing `MODEL_UNAVAILABLE: Analysis backend is not configured`) and leaving local Python backend startup without verified local pinned Moment-DETR + custom CLIP ViT-B/32 asset paths.
- **Files Added / Updated:**
  - `.env.example` (frontend & Next.js server-proxy template, defaulting real mode to `NEXT_PUBLIC_LUMAE_USE_PROXY=true`)
  - `backend/.env.example` (sanitized Python backend template for local CPU, local CUDA, and remote/Colab GPU)
  - `.env.local` & `backend/.env` (actual local configs using verified local assets; both confirmed git-ignored by `.gitignore:39:.env*`)
  - `backend/app/config.py` (zero-dependency `load_backend_env()` with strict process-env precedence, `LUMAE_RUNTIME_MODE`, `LUMAE_CLIP_SOURCE_ROOT`, `LUMAE_CLIP_WEIGHTS_PATH`, and `validate_startup_config()`)
  - `backend/app/inference/moment_detr.py`, `backend/app/inference/runtime.py`, `backend/app/main.py`, `backend/colab/lumae_api.py` (wired `load_pinned_predictor` with SHA-256 verification of `M0_pretrained.ckpt` and `ViT-B-32.pt`, explicit `resolve_runtime_device`, `.eval()`, and `load_backend_env()`)
  - `backend/scripts/doctor.py` (`npm run doctor` preflight CLI)
  - `backend/scripts/run_backend.py` (`npm run dev:backend` canonical launcher with port-conflict check)
  - `scripts/dev_launcher.mjs` (`npm run dev:full` zero-dependency full-stack launcher with remote-target detection, readiness wait, and Windows/POSIX child-tree cleanup)
  - `package.json` (`doctor`, `dev`, `dev:backend`, `dev:full`)
  - `backend/tests/test_env_and_dx.py` (dotenv precedence, doctor diagnostics, explicit CUDA failure, auth fail-closed, SHA mismatch, port conflict, live real-CPU startup/inference/shutdown)
- **Dossier:** `docs/engineering/lumae_v5_2_env_dx_dossier.md`
- **Status:** Local environment configuration, preflight, launcher, proxy connectivity, and real CPU runtime verified; GPU/remote Colab live deployment remains explicitly unverified due to no local CUDA GPU.
