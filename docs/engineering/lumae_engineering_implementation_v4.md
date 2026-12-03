# LUMAE — V4 Engineering Implementation & Refactoring Dossier

**Date:** `2026-12-03`  
**Repository:** [D:/DUT/Se07/CV/lumae](file:///d:/DUT/Se07/CV/lumae)  
**Branch / Base Revision:** `feat/ui_v1` (`1aca6c5`; no commits, branch switches, or pushes performed)  
**Completion Statuses:** `LOCAL_IMPLEMENTATION_COMPLETE` · `LOCAL_INTEGRATION_VERIFIED` · `PARTIAL_WITH_BLOCKERS`  
*(Not claimed: `REAL_INFERENCE_VERIFIED` = **NO**, `GPU_DEPLOYMENT_VERIFIED` = **NO** — local Windows environment has `torch 2.8.0+cpu`, `cuda=False`, and external `run_on_video` is not vendored locally.)*

---

## A. Executive Summary

- **Overall Implementation Result:** Waves **0, 1, and 2** have been implemented, validated through independent wave gates, and verified end-to-end across L1 (static), L2 (unit), and L3 (live HTTP integration between `src/lib/lumaeApi.ts` and `backend/colab/lumae_api.py`).
- **Completed Waves:**
  - **Wave 0 (Engineering Foundation + Read-Only Storage Audit):** Repo-root scoped write guard covering all sealed D1500/D1000/P0–P21/`Source Code/`/`E:\LUMAE` roots, root `pyproject.toml`, `eslint.config.mjs` traversal fix (**3.95× faster lint**), `.streamlit/config.toml` XSRF/CORS restoration, and read-only `research_outputs/` cleanup manifest (`0` deletions).
  - **Wave 1 (Backend Security & Reliability):** SHA-256 checkpoint integrity verification + safe `weights_only=True` (`safe_globals([argparse.Namespace])`), ASGI ingress + mid-stream `150 MiB` upload cap (`HTTP 413`), query count/length bounds, optional bearer/API-key auth with non-local fail-closed (`401`/`503`), single-worker timeout ownership (`504` timeout without prematurely deleting temp files or spawning threads; `/health` flips to `503` while stuck), bounded queue concurrency (`429`), async upload writes, startup stale-temp sweep, and deterministic proposal filtering/sorting.
  - **Wave 2 (Product Integration & Frontend Refactor):** Replaced the disconnected `mockData.ts` pipeline with the canonical API v1 domain model (`analysisTypes.ts`, `analysisView.ts`, `lumaeApi.ts`, `analysisMachine.ts`), added same-origin server-side proxy routes (`/api/lumae/{health,model,analyze}`) keeping `LUMAE_API_TOKEN` out of `NEXT_PUBLIC_*`, built shared accessible `MediaPlayer` fixing dead Volume/Fullscreen and `playbackIntervalOnly`, moved `currentTime` out of root `AnalysisContext` to stop 4Hz app-wide re-renders, fixed ObjectURL probe races & silent `300s` clamping, restored honest empty initial state + explicit `Demo Data Mode` badge, converted `/research` to a Server Component, added Next.js `error.tsx`/`not-found.tsx`, and removed superseded `src/lib/mockData.ts` & dead `AppBackgroundDecoration.tsx`.
- **Actual Product Integration Status:** `VERIFIED (L3)` — Active UI code uses `src/lib/lumaeApi.ts` exclusively, passes Next.js 16 production build (`next build`), and successfully completes real multipart HTTP requests against local FastAPI `backend/colab/lumae_api.py` + `ffprobe`.
- **Actual Deployment Readiness:** `BLOCKED ON L4/L5` — Live Colab GPU execution with pinned upstream `run_on_video` (`MomentDETRPredictor`) and authenticated tunnel deployment remain `NOT VERIFIED` locally.

---

## B. Wave-by-Wave Report

### Wave 0 — Engineering Foundation & Read-Only Storage Audit
- **Objectives:** Protect sealed research releases from test mutations, add Python packaging/tooling config, eliminate non-frontend ESLint crawl, restore Streamlit XSRF/CORS, and audit `research_outputs/` read-only.
- **Findings Addressed:** `F-05`, `F-06`, `F-13`, `F-17`, `F-18`.
- **Changes Made:**
  - Added [data_process/tests/write_guard.py](file:///d:/DUT/Se07/CV/lumae/data_process/tests/write_guard.py), registered once in repo-root [conftest.py](file:///d:/DUT/Se07/CV/lumae/conftest.py), simplified [data_process/tests/conftest.py](file:///d:/DUT/Se07/CV/lumae/data_process/tests/conftest.py) to re-export `REPO_ROOT`/`PROTECTED`/`protected_path` + `isolated_benchmark_output` (no conflicting monkeypatches), and added disposable-fixture tests in [data_process/tests/test_write_guard.py](file:///d:/DUT/Se07/CV/lumae/data_process/tests/test_write_guard.py).
  - Created [pyproject.toml](file:///d:/DUT/Se07/CV/lumae/pyproject.toml) (PEP 621 metadata, optional extras `serving`/`research`/`annotation`/`dev`, `pytest` and `ruff` sections; no fabricated lock pins).
  - Updated [eslint.config.mjs](file:///d:/DUT/Se07/CV/lumae/eslint.config.mjs) to exclude `research_outputs/**`, `audit_outputs/**`, `Source Code/**`, and Python directories (`data_process/**`, `backend/**`, `scripts/**`, `experiments/**`, `docs/**`).
  - Hardened [.streamlit/config.toml](file:///d:/DUT/Se07/CV/lumae/.streamlit/config.toml) (`address = "127.0.0.1"`, `enableCORS = true`, `enableXsrfProtection = true`).
  - Generated read-only manifest [docs/engineering/research_outputs_cleanup_manifest.json](file:///d:/DUT/Se07/CV/lumae/docs/engineering/research_outputs_cleanup_manifest.json) (`0` deletions).
- **Gate Status:** **PASS (VERIFIED)** — `npm run lint` dropped from `35,693 ms` to `9,446 ms` (exit `0`), `pyproject.toml` parsed via `tomllib`, `ruff` clean (`0` errors), `25/25` pytest tests passed (`test_write_guard`, `test_test450`, `test_temporal_sample`, `test_metrics`, `test_lumae_api`).
- **Remaining Risks / Limitations:** Pytest monkeypatch guards Python in-process calls only (not OS-level immutability or external child subprocesses). Exact historical Colab CUDA lock remains unavailable (documented in `pyproject.toml`). Pre-existing workspace condition: `local_data/raw/adsqa/videos` has `0` MP4 files locally, so `test_test378_cutoff_snapshot_and_excluded_preservation` (`parent.audit()` reading raw MP4s) raises `FileNotFoundError` on `'rb'`.

### Wave 1 — Backend Security and Runtime Reliability
- **Objectives:** Harden `backend/colab/lumae_api.py` for safe checkpoint loading, bounded uploads/queries/concurrency, optional token auth / non-local fail-closed, correct timeout worker ownership, and resilient prediction adaptation.
- **Findings Addressed:** `F-02`, `F-03`, `F-04`, `F-07`, `F-08` (and documented `F-09` boundary).
- **Changes Made:**
  - Refactored [backend/colab/lumae_api.py](file:///d:/DUT/Se07/CV/lumae/backend/colab/lumae_api.py):
    - `verify_checkpoint_integrity()` + `load_predictor()`: streaming SHA-256 check against `LUMAE_CHECKPOINT_SHA256` (defaults to verified M0 digest `ad5facec...`) and strict `weights_only=True` with `torch.serialization.safe_globals([argparse.Namespace])` (never downgrades to `weights_only=False`).
    - `MaxRequestBodyMiddleware`: ASGI ingress `Content-Length` + chunked mid-stream byte cap (`150 MiB` binary + `512 KiB` multipart overhead) returning HTTP `413` (`code="UNSUPPORTED_VIDEO"`, `detail_code="VIDEO_TOO_LARGE"`) and suppressing Starlette's generic `400` parse error on mid-stream abort.
    - `validate_queries()`: enforces `LUMAE_MAX_QUERIES=16`, `LUMAE_MAX_QUERY_CHARS=512`, `DEFAULT_MAX_QUERIES_JSON_BYTES=32 KiB`.
    - `verify_request_auth()`: constant-time `hmac.compare_digest` on `Authorization: Bearer` / `X-LUMAE-API-Key`; auto-enforced if `LUMAE_API_TOKEN` is set, `LUMAE_REQUIRE_AUTH=true`, or `LUMAE_API_HOST` is non-loopback (fails closed `503 AUTH_MISCONFIGURED` if non-local without token).
    - `ModelRuntime`: dedicated `ThreadPoolExecutor(max_workers=1)`, bounded waiting slots (`LUMAE_MAX_WAITING_REQUESTS=2`, `429 CONCURRENCY_LIMIT`), early `503` before upload/probe when unready, startup stale `lumae_*.mp4` sweep, async file writes via `asyncio.to_thread`, worker-owned temp-file cleanup in `_run_worker_job`'s `finally:`, `504 ANALYSIS_TIMEOUT` flipping `/health` to `503 worker_timeout_in_flight` until worker exits, optional isolated `LUMAE_ENABLE_WARMUP`, and `torch.cuda.empty_cache()` on CUDA OOM.
    - `adapt_predictions()`: rejects non-finite/out-of-bounds/inverted spans (`502`), drops degenerate zero-width proposals (`|end - start| <= 1e-6`), deterministically sorts by `(-confidence, start, end)`, preserves raw negative saliency.
  - Updated [backend/colab/requirements.txt](file:///d:/DUT/Se07/CV/lumae/backend/colab/requirements.txt), [docs/contracts/lumae-api-v1.md](file:///d:/DUT/Se07/CV/lumae/docs/contracts/lumae-api-v1.md), and expanded [backend/colab/test_lumae_api.py](file:///d:/DUT/Se07/CV/lumae/backend/colab/test_lumae_api.py) to 11 comprehensive tests.
- **Gate Status:** **PASS (VERIFIED L1/L2)** — `ruff` exit `0`; `11/11` tests in `backend/colab/test_lumae_api.py` passed in `3.12s`.
- **Remaining Risks:** Because Python threads executing native CUDA/ffmpeg code cannot be forcibly killed, a permanently hung native call keeps `/health` at HTTP `503` (requiring process/container restart) rather than force-killing the worker. External `run_on_video` compatibility with `weights_only=True` on live Colab GPU is `TODO (L4)`.

### Wave 2 — Product Integration and Frontend Architecture
- **Objectives:** Reconnect the active Next.js UI to the canonical API v1 pipeline, preserve visual design, add server-side auth proxy, fix media/timeline/state/a11y bugs, and remove superseded hardcoded mock code.
- **Findings Addressed:** `F-01`, `F-10`, `F-19`, `F-20` (frontend items).
- **Changes Made:**
  - Updated [src/lib/analysisTypes.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/analysisTypes.ts), [src/lib/analysisView.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/analysisView.ts), [src/lib/lumaeApi.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/lumaeApi.ts) (fixed `AbortSignal` vs timeout distinction, URL protocol check, same-origin proxy path support, `detailCode`, `150 MiB` client usability guard), and [src/lib/useVideoAnalysis.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/useVideoAnalysis.ts).
  - Created pure testable state reducer [src/lib/analysisMachine.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/analysisMachine.ts), server-side proxy helper [src/lib/serverProxy.ts](file:///d:/DUT/Se07/CV/lumae/src/lib/serverProxy.ts), and Next.js Route Handlers [src/app/api/lumae/health/route.ts](file:///d:/DUT/Se07/CV/lumae/src/app/api/lumae/health/route.ts), [model/route.ts](file:///d:/DUT/Se07/CV/lumae/src/app/api/lumae/model/route.ts), and [analyze/route.ts](file:///d:/DUT/Se07/CV/lumae/src/app/api/lumae/analyze/route.ts) + updated [.env.example](file:///d:/DUT/Se07/CV/lumae/.env.example).
  - Refactored [src/context/AnalysisContext.tsx](file:///d:/DUT/Se07/CV/lumae/src/context/AnalysisContext.tsx): empty initial state, monotonic upload/run sequence tokens preventing stale probe/response overwrites, strict ObjectURL revocation, real video metadata validation (no silent `300s` clamping or fake `25s / 1920x1080` fallback), explicit `Demo Data Mode` vs `Live API Mode` (zero silent fallback), and **no `currentTime`/`isPlaying` in root context**.
  - Built shared accessible [src/components/media/MediaPlayer.tsx](file:///d:/DUT/Se07/CV/lumae/src/components/media/MediaPlayer.tsx) (Play/Pause, keyboard `role="slider"` scrub, working Mute/Volume/Fullscreen, working interval-bounded playback) and refactored `VideoPlayer.tsx`, `ProcessingVideoPreview.tsx`, `HeroVideoPreview.tsx`.
  - Refactored `AppHeader.tsx`, `VideoDropzone.tsx`, `UploadedVideoCard.tsx` (real `<video>` preview), `QueryInput.tsx` (intent selector + preset toggle), `ProcessingStagesList.tsx` (`role="progressbar"`), `MomentTimeline.tsx` (dynamic ticks, `MM:SS`, clamped bars, display-only normalized saliency), `MomentExplorerTab.tsx` (actual video jump cards + provenance-labeled Lumae Interpretation), `AllCandidatesTab.tsx`, `TechnicalDetailsTab.tsx` (raw saliency + separated model-level QVHighlights benchmark), all pages under `src/app/` (converting `/research` to a Server Component, adding [error.tsx](file:///d:/DUT/Se07/CV/lumae/src/app/error.tsx) & [not-found.tsx](file:///d:/DUT/Se07/CV/lumae/src/app/not-found.tsx)), and removed `src/lib/mockData.ts` & `src/components/layout/AppBackgroundDecoration.tsx`.
  - Expanded [tests/domain.test.cjs](file:///d:/DUT/Se07/CV/lumae/tests/domain.test.cjs) to 12 tests covering API v1, cancellation vs timeout, proxy auth, and active `analysisMachine.ts` orchestration.
- **Gate Status:** **PASS (VERIFIED L1/L2/L3)** — `npm run lint` (`9,034 ms`, exit `0`), `tsc --noEmit` (exit `0`), `npm run test` (`12/12` pass), `npm run build` (exit `0`, 13 static pages + 3 dynamic Route Handlers), and live L3 FastAPI-to-`lumaeApi.ts` HTTP integration passed.

---

## C. Audit Finding Resolution Matrix

| Finding ID | Previous State | Resolution | Evidence | Status |
|---|---|---|---|---|
| **F-01** | Active UI 100% hardcoded `mockData.ts`; API v1 orphaned | Reconnected `AnalysisContext` & all `/analyze*` routes to `lumaeApi.ts` + `analysisTypes.ts`; removed `mockData.ts` | `tests/domain.test.cjs` (12/12), L3 live HTTP test, `next build` exit `0` | **RESOLVED** |
| **F-02** | Unbounded upload & query count DoS on public tunnel | Added `MaxRequestBodyMiddleware` (`150 MiB` ingress + mid-stream `413`), `LUMAE_MAX_QUERIES=16`, `LUMAE_MAX_QUERY_CHARS=512`, `429` queue cap, bearer auth | `test_lumae_api.py` (11/11 pass) | **RESOLVED** |
| **F-03** | Dead `ANALYSIS_TIMEOUT`; permanent lock deadlock on hang | Single-worker `ThreadPoolExecutor(1)`, worker-owned temp cleanup, `504` timeout + `503` degraded `/health` recovery | `test_timeout_worker_ownership_health_degradation_and_recovery` PASS | **RESOLVED** |
| **F-04** | `torch.load(..., weights_only=False)` without SHA-256 | Replaced in `lumae_api.py` with SHA-256 verification + `weights_only=True` + `safe_globals([argparse.Namespace])`; legacy `train_frozen.py`/`test378.py` deferred to Wave 3 | `test_safe_checkpoint_verification_and_weights_only_true` PASS; live GPU `run_on_video` `TODO` | **PARTIALLY RESOLVED** |
| **F-05** | `conftest.py` unprotected modern `d1500_*`/`Source Code/` | Added comprehensive `write_guard.py` + root `conftest.py` blocking open/mkdir/replace/rename/unlink/rmtree/move/copy across all sealed roots | `test_write_guard.py` (2/2 pass) | **RESOLVED** |
| **F-06** | No root Python packaging/config (`pyproject.toml`) | Created valid root `pyproject.toml` with optional extras, pytest, and ruff config (exact Colab CUDA lock documented as unavailable) | `tomllib` parse OK; `pytest` picks up `configfile: pyproject.toml` | **RESOLVED** |
| **F-07** | Sync `temp.write`, late readiness check, 200 degraded `/health` | Offloaded writes via `asyncio.to_thread`, early `reserve_slot()` `503` before upload/probe, HTTP `503` degraded `/health` | `test_model_not_ready_returns_503_before_probe` PASS | **RESOLVED** |
| **F-08** | HTTP `502` on zero-width proposals; unsorted windows | Filtered `|end-start|<=1e-6`, rejected non-finite/inverted/OOB, sorted deterministically `(-conf, start, end)` | `test_raw_conversion_sorting_zero_width_filtering_and_empty` PASS | **RESOLVED** |
| **F-09** | `ctx_l*2` vs `duration` & `lw_saliency=0` semantic drift | Documented boundary; did not alter historical evaluator or training semantics (per Decision D / Section 8.7) | `docs/contracts/lumae-api-v1.md` | **DEFERRED** |
| **F-10** | Dead Vol/FS, broken interval playback, ObjectURL race, 25s timeline, 4Hz root re-renders | Shared `MediaPlayer`, local `currentTime` in `ResultsPage`, monotonic `uploadSeqRef`, dynamic ticks/clamping | `MediaPlayer.tsx`, `ResultsPage`, `MomentTimeline.tsx`, `AnalysisContext.tsx` | **RESOLVED** |
| **F-11 / F-12 / F-14 / F-15 / F-16** | Research pipeline consolidation, cycles, registry, historical scripts, bulk ruff | Explicitly deferred to Wave 3/4 per Owner Decision D | Out of scope for V4 | **DEFERRED** |
| **F-13** | `eslint.config.mjs` crawled `research_outputs/**` (35.69s) | Excluded non-frontend/Python/artifact dirs; verified active `src/` + `tests/` remain linted | Measured `35,693 ms` → `9,034 ms` (**3.95× faster**), exit `0` | **RESOLVED** |
| **F-17** | `.streamlit/config.toml` disabled CORS & XSRF | Restored `address = "127.0.0.1"`, `enableCORS = true`, `enableXsrfProtection = true` | `.streamlit/config.toml` | **RESOLVED** |
| **F-18** | Leftover temp/test dirs in `research_outputs/` | Read-only reference audit completed; manifest generated; zero deletions per Owner Decision C | `docs/engineering/research_outputs_cleanup_manifest.json` | **PARTIALLY RESOLVED** |
| **F-19** | Frontend a11y, error boundaries, Server Components, honest `/examples` & `/library` | Added `role="slider"`/`tablist`/`tab`/`alert`/`progressbar`, `aria-current`, `error.tsx`/`not-found.tsx`, Server Component `/research`, honest demo presets | `eslint` exit `0`, `next build` exit `0` | **RESOLVED** |

---

## D. File-Level Change Register

| File | Change | Rationale | Risk | Validation |
|---|---|---|---|---|
| `conftest.py`, `data_process/tests/write_guard.py`, `data_process/tests/conftest.py`, `data_process/tests/test_write_guard.py` | Added repo-root scoped write guard + disposable-fixture tests | Protect all sealed `d1500_*`/`d1000_*`/`Source Code/`/`E:\LUMAE` roots against all mutation APIs | Low | `pytest` (31 pass), `ruff` exit `0` |
| `pyproject.toml` | Added root PEP 621 / pytest / ruff config | Establish Python package & test configuration (`F-06`) | Low | `tomllib` parse + `pytest` |
| `eslint.config.mjs` | Added non-frontend directory ignores | Stop ESLint from crawling 143k files in `research_outputs/` (`F-13`) | Low | `npm run lint` (`9.03s`, exit `0`) |
| `.streamlit/config.toml` | Enabled CORS, XSRF, localhost bind | Restore Streamlit security defaults (`F-17`) | Low | Config verified |
| `backend/colab/lumae_api.py`, `requirements.txt`, `test_lumae_api.py`, `docs/contracts/lumae-api-v1.md` | Hardened checkpoint load, streaming limits, auth, worker timeout ownership, proposal adaptation + 11 tests | Resolve Backend P0/P1 defects (`F-02`–`F-04`, `F-07`, `F-08`) | Medium | `pytest` (11/11), `ruff` exit `0`, L3 live HTTP |
| `src/lib/{analysisTypes,analysisView,lumaeApi,useVideoAnalysis,analysisMachine,serverProxy}.ts` | Canonical domain/API transport, cancel vs timeout fix, proxy helpers, pure state reducer | Close frontend/backend split-brain (`F-01`, `F-10`) | Medium | `tsc`, `eslint`, `npm run test` (12/12) |
| `src/app/api/lumae/{health,model,analyze}/route.ts`, `.env.example` | Added Next.js 16 server-side API proxy routes | Keep `LUMAE_API_TOKEN` out of browser bundles (`Section 8.3`) | Low | `next build` (`ƒ` dynamic routes), `tests/domain.test.cjs` |
| `src/context/AnalysisContext.tsx`, `src/components/media/MediaPlayer.tsx`, `src/components/**`, `src/app/**` | Wired UI to `lumaeApi.ts`, isolated playback ticks, fixed media/timeline/a11y/Server Component `/research`, added `error.tsx`/`not-found.tsx`, removed `mockData.ts` & `AppBackgroundDecoration.tsx` | Deliver working real/mock vertical slice (`F-01`, `F-10`, `F-19`) | Medium | `eslint`, `tsc`, `npm run test`, `next build`, L3 HTTP |
| `docs/engineering/{lumae_v4_ledger.md,research_outputs_cleanup_manifest.json,lumae_engineering_implementation_v4.md}` | Added implementation ledger, read-only cleanup manifest, and V4 dossier | Persistent resumption & audit evidence | None | Validated JSON & markdown |

---

## E. Actual Architecture (Post-Implementation)

### 1. Application Execution & API Transport Flow

```mermaid
flowchart LR
    U["User Browser"] --> UI["Next.js 16 Pages (/analyze, /processing, /results)"]
    UI --> CTX["AnalysisContext + analysisMachine.ts (NO playback currentTime)"]
    UI --> MP["Shared MediaPlayer + Local Results currentTime"]
    CTX -->|"mode=mock (explicit Demo Data Mode)"| MOCK["mockAnalysis.ts -> parseAnalysisResponse()"]
    CTX -->|"mode=real (direct URL)"| API["FastAPI lumae_api.py (/api/v1/*)"]
    CTX -->|"mode=real (NEXT_PUBLIC_LUMAE_USE_PROXY=true)"| PROXY["Next.js Route Handlers (/api/lumae/*) + server LUMAE_API_TOKEN"]
    PROXY -->|"Authorization: Bearer"| API
```

### 2. Backend Worker Lifecycle & Request Scheduling

```mermaid
flowchart TD
    REQ["POST /api/v1/analyze"] --> MW["MaxRequestBodyMiddleware (150 MiB ingress + mid-stream -> 413)"]
    MW --> AUTH["verify_request_auth() (Bearer/API-key; non-local fail-closed -> 401/503)"]
    AUTH --> QVAL["validate_queries() (<=16 queries, <=512 chars -> 400)"]
    QVAL --> SLOT["runtime.reserve_slot() (early 503 if unready/stuck; 429 if queue full)"]
    SLOT --> WRITE["Async chunk write via asyncio.to_thread (<=150 MiB)"]
    WRITE --> PROBE["ffprobe (<=30s timeout, <=150s duration -> 422)"]
    PROBE --> WORKER["ThreadPoolExecutor(max_workers=1) owns temp MP4 cleanup in finally:"]
    WORKER -->|"Completes within timeout"| ADAPT["adapt_predictions() (drop zero-width, sort desc) + interpretation() -> 200"]
    WORKER -->|"Timeout"| T504["504 ANALYSIS_TIMEOUT; /health -> 503 until worker exits & unlinks MP4"]
```

### 3. Research vs Runtime Separation
- `backend/colab/lumae_api.py` has **zero imports** from `data_process/` or `experiments/`.
- `src/` communicates exclusively over Schema 1.0 JSON (`GET /api/v1/model`, `POST /api/v1/analyze`), preserving a clean drop-in path for future `UniVTG` adapters without leaking model internals into UI code.

---

## F. Validation Report (L1–L5 Separated)

| Level | Command | Exit Code | Result | Coverage & Limitations |
|---|---|---:|---|---|
| **L1 (Static)** | `npm run lint` (`eslint`) | `0` | `0` errors (`9,034 ms`) | Covers `src/`, `tests/`, root configs; excludes non-frontend dirs. |
| **L1 (Static)** | `npm run typecheck` (`tsc --noEmit`) | `0` | `0` errors | Full TypeScript strict check across all `src/` files. |
| **L1 (Static)** | `npm run build` (`next build`) | `0` | 13 static routes + 3 dynamic `/api/lumae/*` routes | Production Turbopack build verified. |
| **L1 (Static)** | `ruff check --no-cache conftest.py data_process/tests/{write_guard,conftest,test_write_guard}.py backend/colab/{lumae_api,test_lumae_api}.py` | `0` | `All checks passed!` | Scoped to touched Python files (legacy debt untouched per Decision D). |
| **L2 (Unit)** | `npm run test` (`node --test tests/*.test.cjs`) | `0` | `12/12` passed (`3,467.6 ms`) | API v1 parser/transport, cancel vs timeout, `analysisMachine`, `serverProxy`, zero `mockData` check. |
| **L2 (Unit)** | `python -m pytest data_process/tests/{test_write_guard,test_test450,test_temporal_sample,test_metrics}.py backend/colab/test_lumae_api.py -p no:cacheprovider --basetemp=.pytest_tmp/final -q` | `0` | `31 passed in 109.43s` | Write guard (2), Test-450 (6), temporal/metrics (12), backend API (11). Excludes Playwright/Streamlit tests (known local bind-timeout hang documented in Audit V3) and `test_test378_cutoff_snapshot_and_excluded_preservation` (pre-existing missing raw MP4s in `local_data/raw/adsqa/videos/`). |
| **L3 (Integration)** | Live HTTP test (`scratch/l3_integration_check.py`: `lumaeApi.ts` ↔ `uvicorn` `lumae_api.py` + real `ffprobe` on `public/lumae-demo.mp4` + `DistinctFakePredictor`) | `0` | `health=200`, `model=moment-detr-clip-baseline`, `dur=30s (1280x720 h264)`, `distinct_results=true`, `raw_saliency_preserved=true` | Uses `DistinctFakePredictor`; verifies real TCP/multipart/`ffprobe`/adapter/decoder boundary. |
| **L4 (Real Inference)** | *Blocked locally (no CUDA GPU / unvendored `run_on_video`)* | N/A | **NOT VERIFIED** | Run on Colab GPU: `MOMENT_DETR_ROOT=/content/moment_detr MOMENT_DETR_CHECKPOINT=... LUMAE_CHECKPOINT_SHA256=ad5facec... python -c "from backend.colab.lumae_api import runtime; runtime.load(); print(runtime.health_status())"` |
| **L5 (GPU Deployment)** | *Blocked locally (no remote Colab tunnel)* | N/A | **NOT VERIFIED** | Run Colab uvicorn on `0.0.0.0` with `LUMAE_API_TOKEN=<secret>`, configure Next.js `NEXT_PUBLIC_LUMAE_USE_PROXY=true`, `LUMAE_API_BASE_URL=<tunnel>`, `LUMAE_API_TOKEN=<secret>`, and verify `/api/lumae/health` + `/analyze`. |

---

## G. Performance Report

| Metric | Before | After | Delta | Environment | Evidence |
|---|---|---|---|---|---|
| `npm run lint` wall time | `35,693 ms` | `9,034 ms` | **-74.7% (3.95× faster)** | Windows 11, Node/Next 16.3.5 | `VERIFIED` (Stopwatch before/after) |
| `npm run test` wall time | `5,298.7 ms` (10 tests) | `3,467.6 ms` (12 tests) | **-34.6%** (+20% more tests) | Windows 11, Node built-in runner | `VERIFIED` (mock wait `900ms→600ms`) |
| Root `AnalysisContext` re-renders during playback | ~4Hz global re-renders (`currentTime` in root context) | **0** global playback ticks (`currentTime` local to `ResultsPage`) | Eliminated root playback fan-out | Static architecture (`AnalysisContext.tsx` / `ResultsPage`) | `VERIFIED` (code structure; browser Profiler `NOT MEASURED`) |
| Safe `M0_pretrained.ckpt` `weights_only=True` load | `weights_only=False` (unsafe) | `17 ms` (`safe_globals([argparse.Namespace])`) | Safe load with negligible overhead | Windows 11, PyTorch 2.8.0+cpu | `VERIFIED` (Audit V3 / Wave 1 test) |
| Live GPU cold/warm end-to-end latency & VRAM | `NOT MEASURED` | `NOT MEASURED` | N/A | Requires Colab T4/L4 GPU | `TODO (L4/L5)` |

---

## H. Protected Asset Integrity Report

- **Existing User Modifications:** `M .gitignore` (`+Source Code`, `+*.zip`) and untracked `dataset-report.md` verified **100% untouched** via `git status --short` and `git diff .gitignore`.
- **Sealed SHA256SUMS Manifests Re-Verified (`VERIFIED`, byte-for-byte):**
  - `research_outputs/d1500_test378_ai_v1/SHA256SUMS.txt`: **`31 / 31` PASS**
  - `research_outputs/d1500_test300_ai_v1/SHA256SUMS.txt`: **`20 / 20` PASS**
  - `research_outputs/d1500_split_freeze_20261110_01/SHA256SUMS.txt`: **`8 / 8` PASS**
- **Unmodified Roots (Not Re-Hashed Full Tree):** `Source Code/`, `Dataset_Lumae_D1500_Final.zip`, `local_data/`, `E:\LUMAE` — zero writes performed; all newly added to `data_process/tests/write_guard.py`.
- **Pre-existing Local Media Gap:** `local_data/raw/adsqa/videos` does not exist locally (`0` MP4s), documented honestly without modifying any test or manifest.

---

## I. Cleanup Candidate Manifest (Read-Only — Zero Deletions Performed)

Full machine-readable manifest: [docs/engineering/research_outputs_cleanup_manifest.json](file:///d:/DUT/Se07/CV/lumae/docs/engineering/research_outputs_cleanup_manifest.json)

| Classification | Entry Count | Total Files | Total Size (MB) | Guidance |
|---|---:|---:|---:|---|
| **`PROTECTED`** | 15 | 44,293 | **816.012** | **DO NOT TOUCH** (`p0`, `p1`, `p14_p15_*`, `p16_p2`, `p21`, `d1000_*`, `d1500_*`). |
| **`CLEANUP CANDIDATE`** | 43 | 71,796 | **201.873** | Ephemeral `*_tmp`/`*_tests`/`*_regression`/`p0_t*` with **0 local references**; verify zero external Drive/Colab scripts before authorized removal. |
| **`LIKELY EPHEMERAL`** | 12 | 27,324 | **97.014** | Temp/test dirs still mentioned in historical `p0`/`p1`/`p14_p15`/`p16` report logs; keep or archive only with explicit review. |

Additionally, unreferenced frontend static assets (`public/{file,globe,next,vercel,window}.svg`, `public/lumae-demo.png` [1.50 MB]) and unused UI helpers (`src/components/ui/{Buttons,StatusBadge}.tsx`) were **preserved** as separate cleanup candidates pending verification.

---

## J. Budget and Coverage

- **Allocation & Replanning:** Spent minimal reconnaissance time by reusing Audit V3; reallocated extra validation time when Wave 1's chunked-streaming test revealed Starlette's `MultiPartParser` swallowing mid-stream `ApiFailure` as `400` (fixed via `guarded_send` in `MaxRequestBodyMiddleware`) and when React 19 ESLint caught two `react-hooks/set-state-in-effect` cascades in `MediaPlayer.tsx` and `processing/page.tsx` (fixed idiomatically by deriving state / using DOM media events).
- **Intentionally Deferred (per Decision D):** UniVTG runtime integration, CLIP visual feature LRU cache, `test300.py`/`test378.py` script-template extraction, breaking `data_process/` circular imports, historical `scripts/` archival, bulk `ruff` formatting, and physical `research_outputs/` cleanup.

---

## K. Next-Wave Handoff (Waves 3 & 4)

1. **Immediate Colab L4/L5 Verification:** Launch `backend/colab/lumae_api.py` on Colab GPU with `LUMAE_API_TOKEN`, `MOMENT_DETR_ROOT`, `MOMENT_DETR_CHECKPOINT`, verify `weights_only=True` loads `M0_pretrained.ckpt`, and smoke-test `/api/lumae/analyze` through the Next.js proxy.
2. **Wave 3 — AI Inference & Research Hygiene:**
   - Add per-video SHA-256 CLIP visual feature LRU cache + decouple CPU `ffmpeg` decode from the GPU worker lock.
   - Reconcile `ctx_l * 2` vs `duration` coordinate scaling and gate `raw_saliency_scores` provenance before serving any M1 (`lw_saliency=0`) checkpoint.
   - Extract embedded script strings from `test300.py`/`test378.py`, replace `weights_only=False` in `test378.py:387` & `train_frozen.py:236`, break the 3 `data_process/` cycles, and update `experiments/registry.json` from `Source Code/`.
3. **Wave 4 — UniVTG Serving Integration:** Implement a pluggable `PredictorAdapter` behind `backend/colab/lumae_api.py` (keeping schema 1.0 untouched) after benchmarking UniVTG CLIP-only latency/VRAM on Val-150.

---

## L. Final Engineering Verdict

1. **Is the active application connected to the canonical API?** **Yes (`VERIFIED` L1–L3).** `AnalysisContext.tsx` and all `/analyze*` routes use `src/lib/lumaeApi.ts` and `analysisTypes.ts`; `mockData.ts` is removed.
2. **Is mock behavior explicit?** **Yes (`VERIFIED`).** Controlled by `NEXT_PUBLIC_LUMAE_USE_MOCK` or the visible header mode toggle with a persistent `Demo Data Mode` banner and scenario selector; real mode never silently falls back to mock.
3. **Are backend resources bounded?** **Yes (`VERIFIED` L2).** `150 MiB` ASGI ingress + mid-stream upload cap (`413`), `16` queries / `512` chars (`400`), `150s` duration (`422`), `1` active worker + `2` waiting slots (`429`), and server-side inference timeout (`504`).
4. **Is checkpoint loading safe and integrity-verified?** **Locally verified (`VERIFIED` L2), live Colab `run_on_video` `TODO (L4)`.** `lumae_api.py` enforces SHA-256 verification and `weights_only=True` + `safe_globals([argparse.Namespace])` with no fallback to `weights_only=False`.
5. **Is timeout behavior correct for the underlying worker lifecycle?** **Yes (`VERIFIED` L2).** `504` is returned on timeout while the single worker thread retains exclusive GPU + temp-file ownership until exit; `/health` advertises `503 worker_timeout_in_flight` until recovery.
6. **Are research assets protected?** **Yes (`VERIFIED`).** Repo-root `conftest.py` + `write_guard.py` guard all sealed `d1500_*`/`d1000_*`/`p0`–`p21`/`Source Code/`/`Dataset_Lumae_D1500_Final.zip`/`E:\LUMAE` paths across Python mutation APIs (with documented in-process/non-OS limitations).
7. **Did existing user changes survive?** **Yes (`VERIFIED`).** `M .gitignore` and `?? dataset-report.md` are untouched.
8. **Are local integration tests passing?** **Yes (`VERIFIED`).** `12/12` Node tests, `31/31` Python tests (incl. `11/11` backend API tests), `next build`, `tsc --noEmit`, `eslint`, `ruff`, and live L3 HTTP integration (`lumaeApi.ts` ↔ `lumae_api.py` + `ffprobe`) all exited `0`.
9. **Has actual model inference been verified?** **No (`NOT VERIFIED` — L4 blocked locally by absence of CUDA GPU and external `run_on_video`).**
10. **Has live GPU deployment been verified?** **No (`NOT VERIFIED` — L5 blocked locally by absence of remote Colab tunnel).**
11. **What remains before LUMAE can be safely demonstrated?** (a) Run the L4 Colab GPU smoke test with pinned `run_on_video` and `M0_pretrained.ckpt`; (b) configure `LUMAE_API_TOKEN` + `LUMAE_API_BASE_URL` on the Next.js server with `NEXT_PUBLIC_LUMAE_USE_PROXY=true` for an authenticated L5 tunnel demo (or run offline with `NEXT_PUBLIC_LUMAE_USE_MOCK=true` for an explicit Demo Data Mode walkthrough).
