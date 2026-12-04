# LUMAE V5.2 — Backend Architecture Consolidation & Safe Migration Report

- **Date:** 2026-12-04
- **Workspace:** `d:\DUT\Se07\CV\lumae` (branch `feat/ui_v1`, base commit `6d050ad` + clean V5 working-tree handoff)
- **Scope:** Transform the deployment-coupled `backend/colab/` monolith into a clean, modular, environment-independent Python inference backend (`backend/app/`) while preserving API v1 (`schema_version: "1.0"`), Next.js BFF topology, V4 security/reliability controls, V5 visual feature caching, and sealed research/verification assets.
- **Evidence Boundary:** All local execution, contract, numerical parity, and live HTTP checks were verified on **Windows 11 CPU (`Python 3.13.2`, `torch 2.8.0+cpu`, `cuda=False`, 8 CPUs, `Node.js v26.13.0`, Next.js `16.3.5`)** using real `M0_pretrained.ckpt` (SHA-256 `ad5facec...`), pinned Moment-DETR (`b7e553ac`), pinned custom CLIP ViT-B/32 (`ViT-B-32.pt`, `40d36571...`), and approved development fixtures (`public/mock/perfume_ad.mp4`, `public/lumae-demo.mp4`). **Live GPU latency, GPU VRAM, GPU parity, and Colab HTTPS tunnel deployment remain explicitly `NOT VERIFIED`** due to absence of local CUDA hardware.

---

## Independent Completion Statuses

| Status Flag | Verdict | Evidence Classification & Summary |
| --- | --- | --- |
| `BACKEND_INVENTORY_VERIFIED` | **TRUE** | **VERIFIED.** All 12 pre-migration files in `backend/colab/` audited locally (superseding remote `feat/ui_v1` snapshot with local V5 additions). |
| `V5_OVERLAP_RESOLVED` | **TRUE** | **VERIFIED.** Detected active V5 worker (PID 21024 `benchmark_v5.py`, PID 18736 final verification) at session start; held all edits per Decision E until V5 completed `lumae_v5_ledger.md` and `lumae_runtime_optimization_v5.md`. |
| `ARCHITECTURE_DECISION_RECORDED` | **TRUE** | **VERIFIED.** Option B (Pragmatic Layered Modular Monolith) evaluated against Options A & C and documented in Section C. |
| `CANONICAL_BACKEND_ENTRYPOINT_READY` | **TRUE** | **VERIFIED.** `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port <port> --workers 1` started cleanly, passed `/health` `200`, authenticated `/api/v1/model`, `/api/v1/diagnostics`, and real CPU `/api/v1/analyze`. |
| `MODULAR_BACKEND_IMPLEMENTED` | **TRUE** | **VERIFIED.** Layered modules implemented across `backend/app/{api,services,inference,infrastructure}/`, `config.py`, `errors.py`, `manifest.py`, `main.py` with zero dependency cycles and zero FastAPI imports outside `api/` & `main.py`. |
| `DEPLOYMENT_LOGIC_ISOLATED` | **TRUE** | **VERIFIED.** Environment-specific scripts and notebooks isolated under `backend/deployments/{local,colab}/`; `test_architecture.py` proves zero `backend.colab` imports and zero hardcoded `/content/` or `E:\LUMAE` literals in `backend/app/`. |
| `CONFIGURATION_CONSOLIDATED` | **TRUE** | **VERIFIED.** Single canonical config module (`backend/app/config.py`), synchronized `pyproject.toml` + `backend/requirements.txt`, and `backend/.env.example`. |
| `ACTIVE_REFERENCES_MIGRATED` | **TRUE** | **VERIFIED.** `pyproject.toml`, `tests/domain.test.cjs`, `data_process/tests/conftest.py`, `data_process/README.md`, `README.md`, `backend/scripts/*`, and `backend/tests/*` updated; `git grep` confirms `0` unintended active references to `backend.colab` / `backend/colab`. |
| `API_V1_CONTRACT_PRESERVED` | **TRUE** | **VERIFIED.** Byte-identical OpenAPI 3.x JSON match vs Stage D0 baseline (`OPENAPI_PARITY: PASS`), `11/11` API contract tests pass, and live migrated HTTP payloads decode cleanly through production `src/lib/lumaeApi.ts` (`FRONTEND_DECODE_OK`). |
| `REAL_CPU_INFERENCE_PARITY_VERIFIED` | **TRUE** | **VERIFIED.** Exact `0.0` max absolute difference across spans, confidences, proposal ordering, and raw saliency (including negative values) in both `test_real_cpu_numerical_parity_exact` and live canonical Uvicorn HTTP vs `docs/engineering/v5_benchmarks/runtime_parity_cpu_v5.json`. |
| `V5_CACHE_BEHAVIOR_PRESERVED` | **TRUE** | **VERIFIED.** `5/5` cache/concurrency/auth-isolation/parity tests pass; live canonical Uvicorn recorded `cold=1015.03 ms` → `warm=200.14 ms` (`decode_visual_invocations=1`, `misses=1`, `hits=1`). |
| `SECURITY_REGRESSION_PASSED` | **TRUE** | **VERIFIED.** Bearer/API-key auth (`401 AUTH_REQUIRED`), non-local fail-closed (`503 AUTH_MISCONFIGURED`), auth-scoped cache isolation, `413` ingress/streaming limits, `weights_only=True` + SHA-256 checkpoint verification, `0` `.next/static` server-secret leaks. |
| `LOCAL_INTEGRATION_VERIFIED` | **TRUE** | **VERIFIED.** `28/28` backend pytest, `ruff` (`0`), `compileall` (`0`), `npm run lint` (`0`), `npm run typecheck` (`0`), `npm run test` (`12/12`), `npm run build` (`0`), and live `uvicorn` → `lumaeApi.ts` decode all pass. |
| `PROTECTED_ASSETS_PRESERVED` | **TRUE** | **VERIFIED.** Sealed `SHA256SUMS.txt` intact (`d1500_test378_ai_v1` `31/31`, `d1500_test300_ai_v1` `20/20`, `d1500_split_freeze_20261110_01` `8/8`); V4.1 & V5 historical notebooks, manifests, and benchmark JSONs untouched. |
| `COLAB_VERIFICATION_PACKAGE_READY` | **TRUE** | **VERIFIED.** Ruff-clean `backend/deployments/colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb` + 27-asset SHA-256 `docs/engineering/colab_v5_2_asset_manifest.json` verified on disk. |
| `GPU_RUNTIME_VERIFIED` | **NOT VERIFIED** | **TODO (External Blocker).** No local NVIDIA CUDA GPU (`torch 2.8.0+cpu`); requires running `LUMAE_V5_2_Colab_GPU_Verification.ipynb` on Colab GPU. |
| `V5_2_LOCAL_COMPLETE` | **TRUE** | **VERIFIED.** Every locally executable architectural, migration, parity, security, integration, packaging, and documentation gate passed. |
| `PARTIAL_WITH_BLOCKERS` | **TRUE** | **VERIFIED.** External infrastructure blocker only: live CUDA GPU / Colab runtime execution remains pending. |

---

## A. Executive Verdict

- **Backend Architecture Status:** **Consolidated & Environment-Independent (Local Complete; GPU Execution Gated).**
- **Major Decisions:**
  1. Adopted **Option B (Pragmatic Layered Modular Monolith)** under `backend/app/` (`api`, `services`, `inference`, `infrastructure`, `config`, `errors`, `manifest`, `main`).
  2. Preserved the existing **Next.js BFF proxy** (`Browser → Next.js BFF → FastAPI → AI Runtime`) without introducing extra services.
  3. Removed hardcoded Colab `/content/` defaults from core runtime code, enforced strict explicit `LUMAE_DEVICE=cuda` fail-closed semantics (no silent CPU fallback), and isolated Colab/local scripts under `backend/deployments/`.
  4. Retained a minimal, zero-duplication compatibility shim at `backend/colab/lumae_api.py` (`shim.app is main.app`, `shim.runtime is main.runtime`) while retiring 9 obsolete duplicate modules under `backend/colab/` and preserving the two sealed historical V4.1 & V5 notebooks untouched.
  5. Integrated seamlessly with the V5.2 Environment & DX scope extension (`backend/.env` loader, `doctor.py`, `run_backend.py`, `scripts/dev_launcher.mjs`, `test_env_and_dx.py`).
- **Migration Completeness:** `100%` of local code, tests, scripts, manifests, packaging, active references, and documentation migrated and verified.
- **Remaining Blockers:** Live Colab/local CUDA GPU runtime verification (`GPU_RUNTIME_VERIFIED = NOT VERIFIED`).

---

## B. As-Is Backend Audit (Pre-Migration Local Snapshot)

Unlike the historical remote `feat/ui_v1` snapshot (which contained only 7 files), the actual local tree after V5 handoff contained **12 files** under `backend/colab/` (`VERIFIED` by local inspection):

| File | Size / LOC | Class | Responsibility | Key Dependencies | Risk | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `backend/colab/lumae_api.py` | 39,848 B / 989 LOC | Mixed (Config + API + Service + Inference + Infra) | Monolithic FastAPI server, env parsing, errors, auth, query validation, `ffprobe`, adaptation, checkpoint load, `ModelRuntime`, middleware, routes | `fastapi`, `uvicorn`, `feature_cache`, `runtime_adapter`, `run_on_video`, `torch`, `ffprobe` | **High** (15+ mixed concerns, hardcoded `/content/moment_detr` default, global singleton) | `VERIFIED` |
| `backend/colab/feature_cache.py` | 13,414 B / 349 LOC | `INFERENCE RUNTIME` | Bounded LRU+TTL+byte-capped+auth-scoped CPU `float32` visual feature cache | `torch`, stdlib (`hashlib`, `OrderedDict`, `Lock`) | Low (duplicated `_env_*` and `compute_file_sha256`) | `VERIFIED` |
| `backend/colab/runtime_adapter.py` | 22,213 B / 552 LOC | `INFERENCE RUNTIME` | `CachedMomentDETRAdapter` separating visual extraction from grounding | `torch`, `numpy`, `feature_cache`, `ffmpeg`/`ffprobe` | Medium (duplicated `_decode_video_ffmpeg_rgb24` and `_probe_video_geometry`) | `VERIFIED` |
| `backend/colab/profile_runtime.py` | 23,087 B / 527 LOC | `DEVELOPER TOOLING` | Stage-instrumented V4.1 real-inference profiler (`--mode pinned\|official`) | `torch`, `numpy`, `backend.colab.lumae_api`, `ffmpeg` | Medium (coupled directly to `backend.colab.lumae_api`, hardcoded `/content/moment_detr`) | `VERIFIED` |
| `backend/colab/benchmark_v5.py` | 29,121 B / 675 LOC | `DEVELOPER TOOLING` | V5 interleaved parity & cache benchmark harness (B1–B9 + live HTTP B8) | `torch`, `requests`, `uvicorn`, `backend.colab.*` | Medium (mutated global `lumae_api.runtime`) | `VERIFIED` |
| `backend/colab/test_lumae_api.py` | 18,799 B / 470 LOC | `TEST` | 11 contract, security, timeout, and safe checkpoint tests | `pytest`, `fastapi.testclient`, `torch`, `backend.colab.lumae_api` | Low | `VERIFIED` |
| `backend/colab/test_feature_cache.py` | 17,936 B / 363 LOC | `TEST` | 5 cache, concurrency, auth-isolation, and real-CPU `0.0`-diff parity tests | `pytest`, `fastapi.testclient`, `torch`, `backend.colab.*` | Low | `VERIFIED` |
| `backend/colab/model_manifest.json` | 610 B / 25 LOC | `MODEL METADATA` | Frozen schema `1.0` M0 baseline metadata & QVHighlights benchmark | Consumed by `lumae_api.py` & `tests/domain.test.cjs` | Low (co-located inside deployment folder) | `VERIFIED` |
| `backend/colab/requirements.txt` | 368 B / 9 LOC | `CONFIGURATION` | Thin serving deps (`fastapi`, `uvicorn`, `python-multipart`) | Duplicates `pyproject.toml` `[serving]` | Low | `VERIFIED` |
| `backend/colab/README.md` | 4,177 B / 32 LOC | `DEPLOYMENT` | Stale Colab adapter docs (described `weights_only=False` patching & unauthenticated tunnel) | None | **Medium** (obsolete security & endpoint guidance) | `VERIFIED` |
| `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb` | 9,376 B / 230 LOC | `HISTORICAL ARTIFACT` | Sealed V4.1 14-step Colab GPU verification notebook | Calls `backend.colab.lumae_api` & `profile_runtime` | Low (must preserve untouched) | `VERIFIED` |
| `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` | 14,469 B / 387 LOC | `HISTORICAL ARTIFACT` | Sealed V5 11-step Colab GPU optimization notebook | Calls `backend.colab.lumae_api` & `benchmark_v5` | Low (must preserve untouched) | `VERIFIED` |

**As-Is Side Effects & Coupling Identified (`VERIFIED`):**
- Import-time manifest read (`Path(__file__).with_name("model_manifest.json")`) and import-time global `ModelRuntime()` + `ThreadPoolExecutor(max_workers=1)` creation.
- Hardcoded `MOMENT_DETR_ROOT` fallback to `"/content/moment_detr"` inside `ModelRuntime.load()`.
- `sys.path.insert(0, str(root))` dynamic path mutation inside `load_predictor()` (retained and isolated in `backend/app/inference/moment_detr.py` because upstream `moment_detr` is unvendored external code).
- Duplicated `_env_*`, `compute_file_sha256`, `_probe_video_geometry`, and `_decode_video_ffmpeg_rgb24` helpers across `lumae_api.py`, `feature_cache.py`, `runtime_adapter.py`, and `profile_runtime.py`.

---

## C. Architecture Decision Record (ADR-V5.2)

- **Context:** The backend had grown to 2,565 LOC of runtime/tooling Python under `backend/colab/`, with a 989-LOC monolithic `lumae_api.py`, duplicated helpers, Colab path defaults, stale README instructions, and mixed HTTP/ML responsibilities.
- **Options Evaluated:**

| Criterion | Option A: Minimal Relocation | Option B: Pragmatic Layered Modular Monolith *(Chosen)* | Option C: Full Clean Architecture |
| --- | --- | --- | --- |
| Migration effort | Low | Medium (bounded, incremental) | High (excessive ports/adapters/use-cases) |
| Maintainability | Poor (989-LOC monolith persists) | **High** (clear layer & file ownership) | Medium (indirection obscures simple flows) |
| Testability | Coupled to global module state | **High** (`create_app()`, DI constructors, pure modules) | High |
| Runtime safety | Preserved | **High** (single runtime/cache/worker ownership) | Medium (risk of over-fragmented lifecycle) |
| Compatibility | Easy | **High** (zero-duplication shim + identical OpenAPI) | Medium |
| Dependency complexity | Monolithic | **Low** (strict acyclic DAG) | High (many abstract interfaces) |
| Future model integration (V7) | Hard (monolith edits) | **Clean** (swap/extend `inference/` adapter & manifest) | Over-engineered before V7 exists |
| Deployment portability | Partial (still needs config cleanup) | **Full** (CPU, local GPU, Colab, remote GPU) | Full |
| Regression risk | Low | **Low** (verified stage-by-stage with exact parity) | High |

- **Decision:** Adopt **Option B (Pragmatic Layered Modular Monolith)** under `backend/app/` with `backend/app/errors.py` holding the pure Python `ApiFailure` class so lower layers never import FastAPI and never require redundant exception translation boilerplate.
- **Rejected Alternatives:** Option A rejected because it fails to separate HTTP transport from ML inference or eliminate mixed responsibilities; Option C rejected per Decision C (no speculative ports/repositories/DI frameworks).
- **Trade-offs:** Slightly more files (17 focused runtime modules vs 3 large ones), offset by strict DAG dependency direction, zero duplicated video/hash/env helpers, and direct unit testability of every boundary.

---

## D. Final Implemented Repository Structure (`VERIFIED`)

```text
backend/
├── __init__.py                                                (1 LOC)
├── .env.example                                              (41 LOC)
├── README.md                                                (156 LOC)
├── requirements.txt                                           (9 LOC)
├── app/
│   ├── __init__.py                                            (1 LOC)
│   ├── config.py                                            (387 LOC)
│   ├── errors.py                                             (22 LOC)
│   ├── main.py                                               (82 LOC)
│   ├── manifest.py                                           (33 LOC)
│   ├── api/
│   │   ├── __init__.py                                        (1 LOC)
│   │   ├── errors.py                                         (57 LOC)
│   │   ├── middleware.py                                     (76 LOC)
│   │   ├── routes.py                                        (107 LOC)
│   │   ├── security.py                                       (41 LOC)
│   │   └── validation.py                                     (58 LOC)
│   ├── services/
│   │   ├── __init__.py                                        (1 LOC)
│   │   ├── analysis.py                                      (106 LOC)
│   │   └── predictions.py                                   (124 LOC)
│   ├── inference/
│   │   ├── __init__.py                                        (1 LOC)
│   │   ├── adapter.py                                       (487 LOC)
│   │   ├── feature_cache.py                                 (333 LOC)
│   │   ├── moment_detr.py                                   (158 LOC)
│   │   └── runtime.py                                       (357 LOC)
│   └── infrastructure/
│       ├── __init__.py                                        (1 LOC)
│       ├── checkpoint.py                                     (35 LOC)
│       ├── device.py                                         (46 LOC)
│       └── video.py                                         (139 LOC)
├── manifests/
│   └── model_manifest.json                                   (25 LOC)
├── scripts/
│   ├── __init__.py                                            (1 LOC)
│   ├── benchmark_v5.py                                      (668 LOC)
│   ├── doctor.py                                            (288 LOC)
│   ├── profile_runtime.py                                   (523 LOC)
│   └── run_backend.py                                        (89 LOC)
├── tests/
│   ├── __init__.py                                            (1 LOC)
│   ├── test_api.py                                          (462 LOC)
│   ├── test_architecture.py                                 (154 LOC)
│   ├── test_env_and_dx.py                                   (237 LOC)
│   └── test_feature_cache.py                                (342 LOC)
├── deployments/
│   ├── local/
│   │   ├── README.md                                         (34 LOC)
│   │   ├── run_cpu.ps1                                       (18 LOC)
│   │   └── run_local.sh                                      (25 LOC)
│   └── colab/
│       └── LUMAE_V5_2_Colab_GPU_Verification.ipynb          (334 LOC)
└── colab/
    ├── __init__.py                                            (5 LOC)
    ├── lumae_api.py          (89 LOC — minimal zero-duplication compatibility shim)
    ├── LUMAE_V4_1_Colab_GPU_Verification.ipynb              (230 LOC — preserved historical)
    └── LUMAE_V5_Colab_Runtime_Optimization.ipynb            (387 LOC — preserved historical)
```

---

## E. Migration Register

| Original Path / Symbol | New Path | Consumers Updated | Tests | Status |
| --- | --- | --- | --- | --- |
| `lumae_api._env_*`, limits, defaults | `backend/app/config.py` | `api/*`, `inference/*`, `main.py`, `scripts/*`, `colab/lumae_api.py` | `test_api.py`, `test_architecture.py`, `test_env_and_dx.py` | **Migrated & Verified** |
| `lumae_api.ApiFailure` | `backend/app/errors.py` | All layers (`api`, `services`, `inference`, `infrastructure`) | `test_api.py` | **Migrated & Verified** |
| `lumae_api.MANIFEST`, `MODEL`, `backend/colab/model_manifest.json` | `backend/app/manifest.py`, `backend/manifests/model_manifest.json` | `main.py`, `services/*`, `scripts/*`, `tests/domain.test.cjs` | `test_api.py`, `test_architecture.py`, `tests/domain.test.cjs` | **Migrated & Verified** |
| `lumae_api.compute_sha256`, `verify_checkpoint_integrity`, `feature_cache.compute_file_sha256` | `backend/app/infrastructure/checkpoint.py` | `inference/{feature_cache,moment_detr,adapter}.py`, `scripts/*` | `test_api.py`, `test_feature_cache.py` | **Consolidated & Verified** |
| `lumae_api._release_cuda_cache`, inline device selection | `backend/app/infrastructure/device.py` | `inference/{moment_detr,runtime}.py`, `config.py` | `test_architecture.py`, `test_env_and_dx.py` | **Migrated & Verified** |
| `lumae_api.probe_video`, `_safe_unlink`, `cleanup_stale_temp_files`; `runtime_adapter._decode_video_ffmpeg_rgb24`, `_probe_video_geometry` | `backend/app/infrastructure/video.py` | `api/routes.py`, `services/analysis.py`, `inference/{adapter,runtime}.py`, `main.py`, `scripts/*` | `test_api.py`, `test_feature_cache.py` | **Consolidated & Verified** |
| `backend/colab/feature_cache.py` | `backend/app/inference/feature_cache.py` | `api/security.py`, `inference/{adapter,runtime}.py`, `scripts/benchmark_v5.py` | `test_feature_cache.py` (`5/5`) | **Migrated & Verified** |
| `lumae_api.load_predictor` | `backend/app/inference/moment_detr.py` | `inference/runtime.py`, `scripts/{profile_runtime,benchmark_v5}.py` | `test_api.py`, `test_env_and_dx.py` | **Migrated & Verified** |
| `backend/colab/runtime_adapter.py` | `backend/app/inference/adapter.py` | `inference/runtime.py`, `scripts/benchmark_v5.py` | `test_feature_cache.py` (`0.0`-diff parity) | **Migrated & Verified** |
| `lumae_api.ModelRuntime` | `backend/app/inference/runtime.py` | `main.py`, `services/analysis.py`, `api/routes.py` | `test_api.py`, `test_feature_cache.py`, `test_architecture.py` | **Migrated & Verified** |
| `lumae_api.finite_number`, `adapt_predictions`, `interpretation` | `backend/app/services/predictions.py` | `services/analysis.py`, `scripts/*` | `test_api.py`, `test_feature_cache.py` | **Migrated & Verified** |
| `lumae_api.analyze` orchestration | `backend/app/services/analysis.py` | `api/routes.py`, `main.py` | `test_api.py`, `test_feature_cache.py` | **Migrated & Verified** |
| `lumae_api.ERROR_STATUSES`, `error_payload`, `error_response`, handlers | `backend/app/api/errors.py` | `api/middleware.py`, `main.py` | `test_api.py` | **Migrated & Verified** |
| `lumae_api.MaxRequestBodyMiddleware` | `backend/app/api/middleware.py` | `main.py` | `test_api.py` (ingress + streaming `413`) | **Migrated & Verified** |
| `lumae_api.verify_request_auth` | `backend/app/api/security.py` | `api/routes.py` | `test_api.py`, `test_feature_cache.py` | **Migrated & Verified** |
| `lumae_api.validate_queries`, `INTENTS`, MP4 check | `backend/app/api/validation.py` | `api/routes.py` | `test_api.py` | **Migrated & Verified** |
| `lumae_api` route handlers | `backend/app/api/routes.py` | `main.py` | `test_api.py`, `test_feature_cache.py`, live HTTP | **Migrated & Verified** |
| `lumae_api.app`, `lifespan`, `runtime`, `__main__` | `backend/app/main.py` | `colab/lumae_api.py` (shim), `scripts/run_backend.py`, `scripts/benchmark_v5.py`, Uvicorn CLI | `test_api.py`, `test_architecture.py`, live Uvicorn | **Migrated & Verified** |
| `backend/colab/profile_runtime.py` | `backend/scripts/profile_runtime.py` | `backend/scripts/benchmark_v5.py`, `backend/tests/test_feature_cache.py` | CLI `--help` + real CPU parity | **Migrated & Verified** |
| `backend/colab/benchmark_v5.py` | `backend/scripts/benchmark_v5.py` | `LUMAE_V5_2_Colab_GPU_Verification.ipynb` | CLI `--help` + `ruff` | **Migrated & Verified** |
| `backend/colab/test_lumae_api.py`, `test_feature_cache.py` | `backend/tests/test_api.py`, `test_feature_cache.py` (+ `test_architecture.py`, `test_env_and_dx.py`) | `pyproject.toml` `testpaths` | `28/28` pytest pass | **Migrated & Verified** |
| `backend/colab/requirements.txt`, `README.md` | `backend/requirements.txt`, `backend/README.md`, `backend/.env.example` | `README.md`, `LUMAE_V5_2_Colab_GPU_Verification.ipynb` | `VERIFIED` | **Migrated & Verified** |
| `backend/colab/lumae_api.py` (monolith) | `backend/colab/lumae_api.py` (zero-duplication shim) | Historical V4.1/V5 notebooks | `test_legacy_colab_shim_shares_single_canonical_app_and_runtime` | **Compat Shim Verified** |

---

## F. Actual Architecture Diagrams

### 1. System Context & Deployment Topology (Local vs Remote)

```mermaid
flowchart LR
    Browser["Browser (Next.js UI)"] -->|Same-origin HTTPS/HTTP| BFF["Next.js Server BFF (/api/lumae/*)<br/>Holds LUMAE_API_TOKEN server-side"]
    BFF -->|"Local loopback OR Authenticated HTTPS Tunnel / Remote Server"| API["Canonical FastAPI Backend<br/>backend.app.main:app (--workers 1)"]
    API --> AI["Single-Worker AI Runtime<br/>CLIP ViT-B/32 + V5 Feature Cache + Moment-DETR"]

    subgraph Environments["Identical Canonical Application Source"]
        E1["Local CPU (LUMAE_DEVICE=cpu)"]
        E2["Local GPU (LUMAE_DEVICE=cuda)"]
        E3["Colab GPU (deployments/colab notebook)"]
        E4["Remote GPU Server (0.0.0.0 + LUMAE_API_TOKEN)"]
    end
```

### 2. Backend Module Dependency Direction (Strict Acyclic DAG)

```mermaid
flowchart TD
    SHIM["backend/colab/lumae_api.py<br/>(Zero-Duplication Shim)"] --> MAIN["backend/app/main.py<br/>(Composition Root)"]
    MAIN --> API["backend/app/api/<br/>routes, middleware, security, validation, errors"]
    MAIN --> SVC["backend/app/services/<br/>analysis, predictions"]
    MAIN --> INF["backend/app/inference/<br/>runtime, adapter, moment_detr, feature_cache"]
    API --> SVC
    API --> INF
    API --> INFRA["backend/app/infrastructure/<br/>video, checkpoint, device"]
    SVC --> INF
    SVC --> INFRA
    INF --> INFRA
    API --> CORE["backend/app/{config,errors,manifest}.py"]
    SVC --> CORE
    INF --> CORE
    INFRA --> CORE
```

### 3. Request Execution Flow, Worker Ownership & Cache Ownership

```mermaid
sequenceDiagram
    participant Client as Next.js BFF / Client
    participant MW as MaxRequestBodyMiddleware
    participant Route as api/routes.py
    participant Svc as services/analysis.py
    participant RT as inference/runtime.py
    participant Worker as 1-Thread Worker Executor
    participant Cache as VisualFeatureCache (CPU float32)

    Client->>MW: POST /api/v1/analyze (multipart video + queries)
    MW->>MW: Enforce Content-Length & streaming 413 limit
    MW->>Route: Forward request
    Route->>Route: verify_request_auth() -> auth_scope_id
    Route->>Route: validate_queries() & validate_upload_metadata()
    Route->>RT: reserve_slot() (fail-fast 503/429 before disk I/O)
    Route->>Route: Stream 1 MiB chunks -> temp MP4 + inline SHA-256
    Route->>Svc: analyze_video_file(temp_path, sha256, auth_scope_id)
    Svc->>Svc: ffprobe metadata & <=150s duration guard
    Svc->>RT: run_prediction(temp_path, ...) [transfers temp-file ownership]
    RT->>Worker: submit(_run_worker_job)
    Worker->>Cache: get(FeatureCacheFingerprint(sha256, auth_scope_id, ...))
    alt Cache HIT
        Cache-->>Worker: clone immutable CPU float32 (T, 512)
    else Cache MISS
        Worker->>Worker: ffmpeg decode + CLIP visual encode
        Worker->>Cache: validate_and_freeze + put()
    end
    Worker->>Worker: L2 norm + TEF + CLIP text + Moment-DETR forward
    Worker->>Worker: finally: safe_unlink(temp_path) & clear timeout flag
    Worker-->>Svc: raw predictions
    Svc->>Svc: adapt_predictions() + interpretation()
    Svc-->>Client: HTTP 200 Schema 1.0 JSON
```

### 4. Model & Process Lifecycle

```mermaid
stateDiagram-v2
    [*] --> LifespanStartup: uvicorn backend.app.main:app --workers 1
    LifespanStartup --> Degraded503: Missing config / SHA mismatch / CUDA unavailable
    LifespanStartup --> Ready200: SHA-256 verified + weights_only=True + .eval() + Cache ready
    Ready200 --> WorkerBusy: POST /api/v1/analyze (1 active + <=2 waiting)
    WorkerBusy --> Ready200: Job completes + worker unlinks temp MP4
    WorkerBusy --> TimedOut503: Exceeds LUMAE_INFERENCE_TIMEOUT_SECONDS (HTTP 504)
    TimedOut503 --> Ready200: Stuck worker exits + unlinks temp MP4
    Ready200 --> Shutdown: SIGTERM / SIGINT
    Degraded503 --> Shutdown: SIGTERM / SIGINT
    Shutdown --> [*]: feature_cache.clear() + executor.shutdown()
```

---

## G. Configuration, Packaging & Resource Paths

- **Canonical Dependency Declaration:** Root [`pyproject.toml`](../../pyproject.toml) (`[project.optional-dependencies].serving`, `research`, `dev`).
  - `[tool.setuptools.packages.find]` discovers `backend*` and excludes `backend.tests*`.
  - `[tool.setuptools.package-data]` includes `backend = ["manifests/*.json"]` so `backend/app/manifest.py` resolves `model_manifest.json` cleanly in both source-tree and installed-wheel execution (via `importlib.resources` fallback).
  - `[tool.pytest.ini_options]` updated to `testpaths = ["data_process/tests", "backend/tests"]`.
  - `[tool.ruff]` excludes historical sealed notebooks `backend/colab/*.ipynb`.
- **Synchronized Requirements:** [`backend/requirements.txt`](../../backend/requirements.txt) mirrors `pyproject.toml` `[serving]` (`fastapi>=0.115,<1`, `uvicorn>=0.30,<1`, `python-multipart>=0.0.9,<1`) for lightweight Colab/container `pip install -r` flows.
- **Canonical Startup Command:** `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1` (or `python -m backend.scripts.run_backend` / `npm run dev:backend` when loading `backend/.env`).
- **Model Manifest Provenance:** Unchanged (`moment-detr-clip-baseline`, `stage: baseline`, `QVHighlights`, `MR_R1_0_5: 53.23`, `max_video_duration_seconds: 150`).

---

## H. Regression, Quality Gates & Numerical Parity

### Before vs After Architecture Quality Metrics (`VERIFIED`)

| Metric | Before (`backend/colab/`) | After (`backend/app/`) | Verification |
| --- | ---: | ---: | --- |
| Largest runtime module | `989 LOC` (`lumae_api.py`) | `487 LOC` (`adapter.py`); HTTP routes `107 LOC` | `VERIFIED` |
| Mixed-responsibility modules | `1` (15+ concerns in `lumae_api.py`) | `0` | `VERIFIED` |
| Internal dependency cycles | N/A (monolith) | `0` (`test_no_circular_imports_in_backend_app`) | `VERIFIED` |
| FastAPI imports outside `api/` & `main.py` | Coupled throughout monolith | `0` (`test_no_fastapi_imports_outside_api_and_main`) | `VERIFIED` |
| Hardcoded `/content/` or drive literals in core app | `1` (`/content/moment_detr`) | `0` (`test_no_colab_or_hardcoded_deployment_paths_in_canonical_app`) | `VERIFIED` |
| Active legacy references to `backend.colab` | `12+` active sites | `0` active sites (only compat shim + Ruff ignore for sealed `.ipynb`) | `VERIFIED` |
| Duplicate runtime / cache / executor instances | `1` | `1` (`shim.app is main.app`, `shim.runtime is main.runtime`) | `VERIFIED` |
| Backend automated tests | `16 passed` | **`28 passed`** (`+12` architecture & env/DX tests) | `VERIFIED` |

### Regression & Numerical Parity Matrix

| Check | Command / Method | Baseline | Migrated | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| Bytecode compile | `python -m compileall -q backend` | Clean | Exit `0` | Direct execution | **PASS (VERIFIED)** |
| Static lint | `ruff check --no-cache backend` | `0` `.py` errors | Exit `0` (`All checks passed!`) | Direct execution | **PASS (VERIFIED)** |
| Backend unit, cache, arch & DX suite | `python -m pytest backend/tests -p no:cacheprovider -q` | `16 passed` | **`28 passed` in `29.17s`** (exit `0`) | Direct execution | **PASS (VERIFIED)** |
| OpenAPI 3.x contract | `app.openapi()` vs Stage D0 snapshot | 8 routes, 4 API paths | Exact equality (`OPENAPI_PARITY: PASS`) | `d0_baseline_openapi.json` | **PASS (VERIFIED)** |
| Compat shim singleton safety | `backend.colab.lumae_api` vs `backend.app.main` | N/A | `shim.app is app`, `shim.runtime is runtime`, same cache & executor | `test_architecture.py` | **PASS (VERIFIED)** |
| Real CPU numerical parity (unit) | `test_real_cpu_numerical_parity_exact` | `atol=0.0, rtol=0.0` | `0.0` max abs diff (disabled / cold / warm vs reference) | `pytest` pass | **PASS (VERIFIED)** |
| Live canonical Uvicorn + real CPU parity | `uvicorn backend.app.main:app --workers 1` + auth + 3-query `perfume_ad.mp4` | V5 `runtime_parity_cpu_v5.json` P2 top-1 | Exact `0.0` diff (`cold=1015.03 ms`, `warm=200.14 ms`, `decode_visual=1`, `hits=1`, `misses=1`) | Live loopback HTTP | **PASS (VERIFIED)** |
| Frontend contract decode | `src/lib/lumaeApi.ts` (`parseModelInfoResponse`, `parseAnalysisResponse`) | Schema `1.0` | `FRONTEND_DECODE_OK` (`3` preds, `13` saliency scores, `hook=detected`) | Node execution | **PASS (VERIFIED)** |
| Profiler & benchmark CLI smoke | `python -m backend.scripts.{profile_runtime,benchmark_v5} --help` | Works under `backend.colab` | Both print full CLI help cleanly | Direct execution | **PASS (VERIFIED)** |
| Frontend lint / typecheck / test / build | `npm run lint`, `typecheck`, `test`, `build` | All exit `0` (`12/12`) | All exit `0` (`12/12` tests, clean Next.js 16 production build) | Direct execution | **PASS (VERIFIED)** |
| Browser bundle secret scan | Scan `.next/static/**/*.js` | `0` leaks | `BUNDLE_SECRET_LEAKS: []` | Direct execution | **PASS (VERIFIED)** |
| Real GPU numerical parity & VRAM | Colab GPU run | `NOT VERIFIED` | `NOT VERIFIED` (no local CUDA GPU) | Blocked locally | **NOT VERIFIED** |

---

## I. Deployment Compatibility

| Target Environment | Entry Point / Tooling | Device Policy | Readiness |
| --- | --- | --- | --- |
| **Local CPU** | `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1` or `npm run dev:backend` / `backend/deployments/local/run_cpu.ps1` | `LUMAE_DEVICE=cpu` | **VERIFIED** (live real CPU inference) |
| **Local GPU (CUDA)** | `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1` or `backend/deployments/local/run_local.sh` | `LUMAE_DEVICE=cuda` (fails closed if CUDA absent; unit-verified) | **READY (GPU execution NOT VERIFIED locally)** |
| **Google Colab GPU** | `backend/deployments/colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb` + `docs/engineering/colab_v5_2_asset_manifest.json` | `LUMAE_DEVICE=cuda`, interactive `getpass` token | **PACKAGE READY (live Colab execution NOT VERIFIED)** |
| **Remote GPU Server** | `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1` | `LUMAE_DEVICE=cuda`, mandatory `LUMAE_API_TOKEN` (`503` fail-closed if unset) | **READY (remote deployment NOT VERIFIED)** |

---

## J. Legacy Reference Report

- **Migrated Active References (`VERIFIED`):**
  - `pyproject.toml`: `testpaths`, `setuptools.packages.find`, `package-data`, Ruff exclude for sealed `.ipynb`.
  - `tests/domain.test.cjs`: manifest path updated to `../backend/manifests/model_manifest.json`.
  - `data_process/tests/conftest.py`, `data_process/README.md`, `README.md`: updated active directory and README references.
  - `backend/scripts/profile_runtime.py`, `backend/scripts/benchmark_v5.py`, `backend/tests/*`: migrated to `backend.app.*`.
- **Retained Compatibility Path:**
  - `backend/colab/lumae_api.py` (89 LOC) + `backend/colab/__init__.py` (5 LOC). Zero runtime duplication; re-exports canonical `app` and `runtime` singletons. **Deprecation criteria:** remove after V5.1 Colab GPU verification succeeds on `backend.app.main:app`.
- **Preserved Historical References (Untouched by Design):**
  - `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb`, `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb`
  - `docs/engineering/colab_v4_1_asset_manifest.json`, `docs/engineering/colab_v5_asset_manifest.json`
  - `docs/engineering/lumae_engineering_implementation_v4.md`, `lumae_v4_ledger.md`, `lumae_runtime_verification_v4_1.md`, `lumae_v4_1_ledger.md`, `lumae_runtime_optimization_v5.md`, `lumae_v5_ledger.md`, `runtime_baseline_cpu_v4_1.json`, `v5_benchmarks/*`
  - `docs/integration/m0-baseline-vertical-slice.md`, `docs/research/local-colab-boundary.md`, `docs/reproducibility/*`, `scripts/finalize_p0_report.py`

---

## K. Protected Asset Integrity (`VERIFIED`)

- **Sealed Dataset Releases (SHA-256 Re-verified Post-Migration):**
  - `research_outputs/d1500_test378_ai_v1/SHA256SUMS.txt`: **`31/31 OK`**
  - `research_outputs/d1500_test300_ai_v1/SHA256SUMS.txt`: **`20/20 OK`**
  - `research_outputs/d1500_split_freeze_20261110_01/SHA256SUMS.txt`: **`8/8 OK`**
- **Unmodified Protected Assets:** Zero mutations to `research_outputs/`, `Source Code/`, `Dataset_Lumae_D1500_Final.zip`, `local_data/`, `E:\LUMAE`, checkpoints, CLIP weights, or V4.1/V5 historical verification artifacts.
- **Preserved Concurrent/User Work:** All V5 runtime optimization work (`feature_cache`, `adapter`, `v5_benchmarks`) and V5.2 Environment/DX additions (`config.py` dotenv/validation, `doctor.py`, `run_backend.py`, `scripts/dev_launcher.mjs`, `test_env_and_dx.py`, `lumae_v5_2_env_dx_dossier.md`) preserved intact.

---

## L. Budget & Coverage Summary

- **Observed Allocation:** ~15% repository state & V5 handoff gating (held edits until V5 completed cleanly), ~20% backend responsibility/dependency audit & ADR, ~35% incremental Stage D1–D6 migration, ~20% regression/OpenAPI/CPU-parity/live-HTTP/frontend validation, ~10% documentation & V5.2 Colab manifest generation.
- **Replanning Decisions:**
  1. Honored Decision E immediately upon detecting active V5 processes (`PID 21024`, `PID 18736`), avoiding destructive file collisions.
  2. Refined `test_architecture.py` to inspect AST non-docstring string literals after catching a false positive on prose in `config.py`'s module docstring.
  3. Isolated live Uvicorn and `pytest` runs after observing concurrent temp-directory startup cleanup race between two simultaneously launched backend instances.
- **Deferred Work:** Live GPU benchmarking/parity and browser-to-Colab-GPU testing deferred to Colab GPU session (V5.1); public showcase root README deferred to V9; UniVTG and fine-tuned D1500 checkpoint serving deferred to V7.

---

## M. Next-Wave Handoff

1. **V5.1 — GPU Runtime Verification (Immediate Next Step):** Run `backend/deployments/colab/LUMAE_V5_2_Colab_GPU_Verification.ipynb` on Google Colab GPU (T4/L4/A100) to capture GPU parity, GPU latency/VRAM speedup, and authenticated Next.js-proxy browser-to-GPU verification against the migrated `backend.app.main:app`. Once verified, `backend/colab/lumae_api.py` can be safely retired.
2. **V6 — Research Engineering Consolidation:** Offline `data_process/` and `experiments/` pipelines remain cleanly isolated from online serving (`backend/app/` has zero imports from `data_process/` or `experiments/`).
3. **V7 — Fine-Tuned Model Serving:** Future fine-tuned D1500 Moment-DETR or UniVTG checkpoints can plug into `backend/app/inference/` (`moment_detr.py` / new predictor adapter) and `backend/manifests/model_manifest.json` without changing HTTP routes, security middleware, or schema `1.0` contracts.
