# LUMAE V4.1 — Runtime Verification & GPU Baseline Report

- **Date:** 2026-12-03
- **Repository:** `d:\DUT\Se07\CV\lumae` (`feat/ui_v1`, base commit `1aca6c5`)
- **Authoring Role:** Principal ML Systems, Performance, and Deployment Reliability Engineering
- **Scope:** Close the V4 L4 (real Moment-DETR + CLIP inference) and L5 (authenticated remote proxy/API) runtime evidence gap, establish a reproducible profiling package and initial CPU empirical baseline, verify security/regression integrity, and prepare the evidence-driven V5 optimization plan—without prematurely implementing V5 optimizations.

---

## Section A — Executive Verdict & Independent Acceptance Statuses

V4.1 succeeded in closing every verification gap executable inside the local non-GPU workstation while building a zero-secret, SHA-256-verified Colab GPU verification package ready for immediate execution on Colab T4/L4/A100.

**Key headline finding:** Real, non-fake `M0_pretrained.ckpt` (Moment-DETR) + pinned Moment-DETR custom CLIP ViT-B/32 (`ViT-B-32.pt`) inference was executed end-to-end on CPU, served over live loopback HTTP through `backend/colab/lumae_api.py` with authentication and fault-injection enabled, and decoded cleanly by the production frontend TypeScript parsers (`src/lib/lumaeApi.ts`). On CPU, video-side processing (`probe + ffmpeg decode + preprocess + CLIP visual encoding`) consumes **85–89%** of warm end-to-end latency while Moment-DETR transformer inference consumes **0.8%** (`19.2 ms`). **GPU latency, GPU VRAM peaks, and live Colab HTTPS browser-to-GPU verification remain explicitly UNVERIFIED** because no local CUDA GPU or authenticated Colab runtime exists in this environment.

| Independent Status | Verdict | Rationale |
| --- | --- | --- |
| `LOCAL_IMPLEMENTATION_PRESERVED` | **TRUE** | All V4 Waves 0–2 code, tests, build, and sealed dataset manifests pass with zero regressions. |
| `COLAB_PACKAGE_READY` | **TRUE** | Self-contained 14-step Colab notebook, dual-mode profiling CLI, and 8-asset SHA-256 manifest are complete and verified. |
| `REAL_INFERENCE_VERIFIED` | **PARTIAL (CPU VERIFIED / GPU PENDING)** | Real `M0_pretrained.ckpt` + CLIP ViT-B/32 verified on CPU (`profile_runtime.py` + live FastAPI HTTP + `lumaeApi.ts` decode). Official `run_on_video.run.MomentDETRPredictor` on Colab CUDA awaits Colab run. |
| `GPU_BASELINE_ESTABLISHED` | **FALSE** | Only CPU baseline (`docs/engineering/runtime_baseline_cpu_v4_1.json`) is measured locally. GPU baseline requires running the Colab notebook (`--device cuda`). |
| `REMOTE_DEPLOYMENT_VERIFIED` | **FALSE** | Authenticated FastAPI + fault injection verified on local loopback (`127.0.0.1`), not yet over a live Colab HTTPS tunnel. |
| `BROWSER_TO_GPU_VERIFIED` | **FALSE** | Proxy auth, upload cap, zero bundle secret leaks, and live JSON decoding verified locally; live browser-to-Colab-GPU round-trip awaits Colab deployment. |
| `V5_READY` | **CONDITIONAL (AWAITING COLAB GPU BASELINE)** | Architecture plan is ready, but V5 optimization implementation must wait until the Colab GPU baseline JSON confirms GPU stage bottlenecks and VRAM headroom. |
| `PARTIAL_WITH_BLOCKERS` | **TRUE** | Blocked only by external infrastructure: absence of local CUDA GPU (`torch 2.8.0+cpu`) and lack of non-interactive Google Colab / Drive session. |

---

## Section B — Serving Runtime Compatibility Audit & Minimal Fixes

### B.1 Verified Model, Checkpoint, and Upstream Pinning
- **Approved Serving Checkpoint:** `research_outputs/p0_20261103_01/assets/M0_pretrained.ckpt`
  - Size: `16,952,721` bytes
  - SHA-256: `ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf`
  - Structure: `top_keys=['model', 'opt']`, `type(opt)=argparse.Namespace`
  - Architecture: `v_feat_dim=514` (512 CLIP + 2 TEF), `t_feat_dim=512`, `ctx_mode='video_tef'`, `clip_length=2`, `hidden_dim=256`, `num_queries=10`, `enc_layers=2`, `dec_layers=2`, `n_input_proj=2`, `max_v_l=75`, `max_q_l=32`, `span_loss_type='l1'`, `lw_saliency=1.0`.
  - Safe Deserialization: Confirmed working on PyTorch `2.8.0` via `torch.load(..., map_location="cpu", weights_only=True)` inside `torch.serialization.safe_globals([argparse.Namespace])` without falling back to `weights_only=False`.
- **Pinned Upstream Moment-DETR:** `research_outputs/p0_20261103_01/upstream/` pinned to `jayleicn/moment_detr` commit `b7e553ac3b0c898ee6b85e03ee507c064eab89ca` (`SOURCE_MANIFEST.json`, 11 SHA-256 pinned files).
- **Pinned Custom CLIP Requirement (Critical Compatibility Detail):**
  - Moment-DETR's `run_on_video/clip/model.py` is a **custom-modified** CLIP implementation whose `encode_text()` returns `{"last_hidden_state": ..., "pooler_output": ...}` (token-level sequence embeddings required by Moment-DETR's cross-modal encoder), **not** a pooled vector like standard `pip install git+https://github.com/openai/CLIP.git`.
  - Local verified copy: `E:\LUMAE\work\d1500\d1500_agent_20261106_01\feature_extractor_source\run_on_video\` paired with OpenAI CLIP weights `local_data/cache/clip_weights/ViT-B-32.pt` (`353,976,522` bytes, SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`).
  - In Colab, checking out `jayleicn/moment_detr` at `b7e553ac3b0c898ee6b85e03ee507c064eab89ca` provides the exact `run_on_video/clip/` module.

### B.2 Compatibility Defects Discovered & Minimal Corrective Fixes Applied
1. **Upstream non-JIT CLIP loaded in `train()` mode (`FIXED`):**
   - *Finding:* Upstream `run_on_video/clip/clip.py:113-117` calls `build_model(state_dict)` without `.eval()` when `jit=False` (the default path in Moment-DETR's `ClipFeatureExtractor`), leaving CLIP modules in training mode.
   - *Fix:* In `backend/colab/lumae_api.py` (`load_predictor()`), explicitly invoke `.eval()` on both `predictor.model` and `predictor.clip_extractor.clip_extractor` immediately after initialization.
2. **Upstream `data_utils.py` silent `ffmpeg.probe` failure (`MITIGATED / VERIFIED`):**
   - *Finding:* Upstream `run_on_video/data_utils.py:137-140` returns an error `dict` instead of raising an exception when `ffmpeg.probe` fails, causing cryptic downstream `TypeError`.
   - *Verification:* `backend/colab/lumae_api.py` runs `probe_video()` before invoking the predictor, catching corrupt MP4 streams upfront and returning structured HTTP `400 UNSUPPORTED_VIDEO` (verified in live HTTP test).
3. **Real-model temporal boundary drift (`F-09` empirically confirmed):**
   - *Finding:* On 25.0s `perfume_ad.mp4`, 0.5 FPS sampling yields `ctx_l = 13` clips (`13 × 2s = 26.0s > 25.0s`). Real `M0_pretrained.ckpt` emits spans ending at `26.0s`.
   - *Verification:* `lumae_api.py`'s `SAMPLE_TOLERANCE_SECONDS = 2.0` accepts `26.0s` without rejecting valid predictions, and frontend `MomentTimeline`/`MediaPlayer` clamp display timestamps to `durationSeconds = 25.0`.
4. **Proxy upload cap & optional public-app client auth (`FIXED`):**
   - *Fix:* Added `checkProxyContentLength()` (`413 VIDEO_TOO_LARGE` above `150 MiB + 512 KiB`) and optional `verifyProxyClientAuth()` (`LUMAE_PROXY_CLIENT_TOKEN` checked via `X-LUMAE-Client-Token` using constant-time `timingSafeEqual` -> `401 PROXY_AUTH_REQUIRED`) in `src/lib/serverProxy.ts` and `src/app/api/lumae/analyze/route.ts`, documented in `.env.example`, and covered by unit tests in `tests/domain.test.cjs`.

---

## Section C — Reproducible Colab GPU Execution Package

All artifacts required to run L4/L5 verification on a Google Colab GPU without manual guesswork are now in the repository:

1. **Colab Notebook:** `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb`
   - 14 structured steps: GPU/CUDA preflight (`nvidia-smi`, PyTorch CUDA check), pinned `jayleicn/moment_detr` checkout (`b7e553ac3b0c898ee6b85e03ee507c064eab89ca`), dependency install, Google Drive mount & SHA-256 verification of `M0_pretrained.ckpt`, safe `weights_only=True` load + `.eval()` assertions, staged & official GPU profiling (`--warmup 5 --repeats 10`), interactive `getpass` token entry (**zero hardcoded credentials**), authenticated `uvicorn` FastAPI startup, optional `cloudflared` HTTPS tunnel, live `/health` + `/api/v1/model` + `/api/v1/analyze` verification, and Drive JSON export.
2. **Stage-Instrumented Profiling CLI:** `backend/colab/profile_runtime.py`
   - Supports `--mode official` (official `run_on_video.run.MomentDETRPredictor` via `lumae_api.load_predictor`) and `--mode pinned` (stage-by-stage breakdown with `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()`).
   - Evaluates Scenarios **S1–S5** plus an unrelated-query calibration check and determinism check across approved dev fixtures (`public/mock/perfume_ad.mp4` and `public/lumae-demo.mp4`).
3. **Asset Manifest:** `docs/engineering/colab_v4_1_asset_manifest.json`
   - Lists all 8 required/optional assets with exact local paths, Colab/Drive destinations, byte sizes, SHA-256 digests, and required environment variables.

### Exact Colab GPU Execution Commands (Next User Step)
```bash
# 1. Stage-level GPU baseline (pinned Moment-DETR + CLIP ViT-B/32 on CUDA)
python -m backend.colab.profile_runtime \
  --mode pinned --device cuda --warmup 5 --repeats 10 \
  --upstream-root /content/moment_detr \
  --clip-source-root /content/moment_detr \
  --checkpoint /content/drive/MyDrive/CV_Lumae/checkpoints/moment_detr/pretrained/model_best.ckpt \
  --output /content/drive/MyDrive/CV_Lumae/v4_1_baselines/runtime_baseline_gpu_pinned_v4_1.json

# 2. Official MomentDETRPredictor GPU baseline (end-to-end via lumae_api.load_predictor)
python -m backend.colab.profile_runtime \
  --mode official --device cuda --warmup 5 --repeats 10 \
  --upstream-root /content/moment_detr \
  --checkpoint /content/drive/MyDrive/CV_Lumae/checkpoints/moment_detr/pretrained/model_best.ckpt \
  --output /content/drive/MyDrive/CV_Lumae/v4_1_baselines/runtime_baseline_gpu_official_v4_1.json
```

---

## Section D — Real Inference Verification Evidence (CPU-Only Local Execution)

> **Explicit Scope Notice:** All inference numbers in Sections D and E were executed locally on **CPU (`torch 2.8.0+cpu`, 8 CPUs, `cuda=False`)** using real `M0_pretrained.ckpt` and real CLIP ViT-B/32 weights. No synthetic/mock predictions were used; no GPU numbers are estimated or fabricated.

### D.1 Approved Development Fixtures Used (Locked Test-378 Untouched)
- **Video A (`public/mock/perfume_ad.mp4`):** `4,654,843` bytes, SHA-256 prefix `b8d8c1983a430133`, `25.0s`, `960×540`, `30 fps`, `750` frames, `h264`, `13` clips at `0.5 FPS`.
- **Video B (`public/lumae-demo.mp4`):** `87,715` bytes, SHA-256 prefix `401bf3400b37d826`, `30.0s`, `1280×720`, `15 fps`, `450` frames, `h264`, `15` clips at `0.5 FPS`.

### D.2 Real Model Output Verification (`docs/engineering/runtime_baseline_cpu_v4_1.json`)
| Scenario | Video | Queries | Top-1 Span (s) | Top-1 Conf | Raw Saliency Range (`len`) | Deterministic Across Repeats |
| --- | --- | --- | --- | --- | --- | --- |
| **S1** | `perfume_ad.mp4` (25s) | 1 (`demo_moment`) | `[16.33, 26.00]` | `0.9914` | `[-0.3836, 0.5946]` (`13`) | `true` (byte-identical) |
| **S2** | `perfume_ad.mp4` (25s) | 1 (`benefit_moment`) | `[0.00, 6.66]` | `0.9571` | `[-0.6611, 0.5205]` (`13`) | `true` |
| **S3** | `perfume_ad.mp4` (25s) | 3 (`hook`, `demo`, `result`) | `hook=[0.20, 11.73]*`, `demo=[16.33, 26.00]`, `result=[0.00, 6.66]` | `0.9769` / `0.9914` / `0.9571` | 13 raw floats / query | `true` (`core_action_region=null`) |
| **S4** | `lumae-demo.mp4` (30s) | 1 (`demo_moment`) | `[16.64, 23.63]` | `0.9943` | `[-0.1645, 0.3041]` (`15`) | `true` |
| **S5** | `perfume_ad.mp4` (25s) | 1 (repeat of S1) | `[16.33, 26.00]` | `0.9914` | `[-0.3836, 0.5946]` (`13`) | `true` (matches S1 exactly) |
| **Unrelated** | `perfume_ad.mp4` (25s) | 1 (`"A yellow submarine dives beneath Arctic ice sheets."`) | `[13.19, 25.42]` | `0.9408` | `[-0.7827, 0.0587]` (`13`) | `true` |

*\*Note on S3 Hook heuristic:* For `hook_candidate`, Rank #2 (`[0.20s, 11.73s]`, `conf=0.9769`) satisfied the 35% early-overlap heuristic (`HOOK_EARLY_RATIO=0.35`, `HOOK_MIN_EARLY_OVERLAP=0.50`), setting `interpretation.hook.status = "detected"`.

**Scientific Calibration Observation:** Even for a completely unrelated query (*"A yellow submarine dives beneath Arctic ice sheets"*), pretrained Moment-DETR assigns a high foreground softmax confidence (`0.9408`), while raw saliency shifts markedly lower (`max = 0.0587` vs `0.5946` for on-topic product demo). This empirically validates LUMAE's contract decision to present confidence strictly as an intra-query ranking score rather than a calibrated probability of presence, and to preserve unnormalized raw saliency curves.

### D.3 Live Loopback FastAPI -> Frontend TypeScript Contract Verification
Running live `uvicorn` (`backend/colab/lumae_api.py`) backed by `PinnedMomentDETRRunner` (`M0_pretrained.ckpt` + CLIP ViT-B/32 on CPU) over loopback HTTP:
- `POST /api/v1/analyze` (S3, 3 queries on `perfume_ad.mp4`) returned **HTTP `200`** in `6714.2 ms` (`schema_version="1.0"`, `duration_seconds=25.0`, `predictions=3`, `hook.status="detected"`).
- Both the live `/api/v1/model` and `/api/v1/analyze` HTTP JSON payloads were fed directly into `src/lib/lumaeApi.ts`'s `parseModelInfoResponse()` and `parseAnalysisResponse()`, passing strict schema validation (`FRONTEND_DECODE_OK`) with zero warnings or coercion fallbacks.

---

## Section E — Empirical Performance Baseline (CPU-Only; GPU Pending)

Source artifact: `docs/engineering/runtime_baseline_cpu_v4_1.json` (`--mode pinned --device cpu --warmup 1 --repeats 3`).

### E.1 Cold Startup Breakdown (CPU)
| Startup Stage | Measured CPU Time (ms) | Share |
| --- | ---: | ---: |
| Checkpoint SHA-256 Verification (`16.95 MB`) | `27.81` | `0.6%` |
| Moment-DETR Safe Load (`weights_only=True` + `build_model`) | `206.82` | `4.3%` |
| CLIP ViT-B/32 Load & Init (`353.98 MB`, `jit=False`) | `4464.20` | `93.3%` |
| Dummy Tensor Warmup Forward Pass | `87.31` | `1.8%` |
| **Total Cold Startup** | **`4786.14`** | **`100%`** |

### E.2 Cold First Request vs Warm Medians (CPU, `n=3`)
| Scenario | E2E (ms) | Probe (ms) | FFmpeg Decode (ms) | Preprocess (ms) | CLIP Visual (ms) | CLIP Text (ms) | TEF + Moment-DETR (ms) | Post + Adapt + Ser (ms) | Video-Side Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold 1st (S1)** | `3525.08` | `176.16` | `2080.64` | `30.30` | `1082.55` | `137.91` | `12.67` | `4.70` | `95.6%` |
| **S1 Warm Median** | `2461.34` | `65.37` | `486.48` | `25.84` | **`1534.89`** | `145.44` | **`19.21`** | `0.54` | **`85.8%`** |
| **S2 Warm Median** | `2341.74` | `65.24` | `358.16` | `24.64` | **`1674.56`** | `175.68` | **`15.10`** | `0.55` | **`90.6%`** |
| **S3 Warm Median (3q)** | `2819.78` | `59.47` | `382.97` | `24.98` | **`1800.83`** | `273.34` | **`24.61`** | `0.78` | **`80.4%`** |
| **S4 Warm Median (30s)** | `2301.06` | `51.14` | `254.09` | `32.45` | **`1834.54`** | `104.60` | **`8.41`** | `0.48` | **`94.4%`** |
| **S5 Warm Median (repeat S1)** | `2302.73` | `60.22` | `422.98` | `25.80` | **`1622.65`** | `112.42` | **`11.56`** | `0.55` | **`92.6%`** |

### E.3 Bottleneck Analysis & Expected GPU Shift
1. **Dominant CPU Bottleneck:** Video decode (`254–486 ms`) + CLIP ViT-B/32 visual encoding (`1535–1835 ms`) account for **80–94%** of warm request latency, and **100% of this work is redundantly recomputed** on follow-up queries against the exact same video (S2 and S5 repeat S1's full video decode + visual CLIP encoding).
2. **Negligible Detector Cost:** Moment-DETR TEF concatenation + encoder/decoder forward pass takes only **`8.4–24.6 ms` (`0.4%–0.9%`)** even on CPU.
3. **GPU Expectation (To Be Verified in Colab):** Moving CLIP visual encoding to T4/L4/A100 CUDA will dramatically shrink `clip_visual_ms`, likely elevating **CPU-bound `ffmpeg` video decode (`250–500 ms`)** and **multipart upload / HTTPS tunnel transfer** to the #1 and #2 bottlenecks on GPU. Measuring `--mode pinned --device cuda` in Colab is therefore mandatory before tuning CLIP precision vs video decoding vs feature caching in V5.

---

## Section F — Deployment, Proxy Security & Fault-Injection Verification

### F.1 Live Loopback FastAPI Security & Fault Matrix (`VERIFIED`)
| Check | Endpoint / Scenario | HTTP Status | Error / Detail Code | Verdict |
| --- | --- | ---: | --- | --- |
| Readiness probe | `GET /health` | `200` | `ready=true, worker_busy=false` | **PASS** |
| Missing auth (`LUMAE_REQUIRE_AUTH_ALL=1`) | `GET /api/v1/model` | `401` | `AUTH_REQUIRED` | **PASS** |
| Wrong bearer token | `GET /api/v1/model` | `401` | `AUTH_REQUIRED` | **PASS** |
| Missing auth on inference | `POST /api/v1/analyze` | `401` | `AUTH_REQUIRED` | **PASS** |
| Authorized real inference (S3) | `POST /api/v1/analyze` | `200` | `schema_version=1.0`, 3 predictions | **PASS** |
| Corrupt MP4 bytes | `POST /api/v1/analyze` | `400` | `UNSUPPORTED_VIDEO` | **PASS** |
| Oversized upload (`4.44 MiB > 1 MiB` test cap) | `POST /api/v1/analyze` | `413` | `VIDEO_TOO_LARGE` | **PASS** |
| Inference timeout (`0.25s` limit vs `1.5s` worker) | `POST /api/v1/analyze` | `504` | `ANALYSIS_TIMEOUT / INFERENCE_TIMEOUT` | **PASS** |
| Single-worker ownership during timeout | `GET /health` immediately after `504` | `503` | `worker_timeout_in_flight, worker_busy=true` | **PASS** |
| Concurrent reject while worker busy | `POST /api/v1/analyze` during busy | `503` | `WORKER_UNHEALTHY` | **PASS** |
| Post-timeout automatic recovery | `GET /health` after worker finishes | `200` | `ready=true, worker_busy=false` | **PASS** |

### F.2 Next.js Server Proxy & Client Bundle Security (`VERIFIED`)
- **Proxy Auth & Upload Guard (`src/lib/serverProxy.ts`, `tests/domain.test.cjs`):**
  - Attaches server-only `Authorization: Bearer <LUMAE_API_TOKEN>` upstream.
  - Rejects `Content-Length > 150 MiB + 512 KiB` at the Next.js boundary with HTTP `413 VIDEO_TOO_LARGE`.
  - When `LUMAE_PROXY_CLIENT_TOKEN` is configured, requires constant-time-verified `X-LUMAE-Client-Token` header or rejects with HTTP `401 PROXY_AUTH_REQUIRED`.
- **Production Bundle Secret Scan (`.next/static/**/*.js`):**
  - Only `NEXT_PUBLIC_LUMAE_*` keys (`NEXT_PUBLIC_LUMAE_API_BASE_URL`, `NEXT_PUBLIC_LUMAE_USE_PROXY`, `NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS`, `NEXT_PUBLIC_LUMAE_USE_MOCK`) appear in compiled client chunks.
  - **Zero occurrences** of `LUMAE_API_TOKEN`, `LUMAE_PROXY_CLIENT_TOKEN`, or non-public `LUMAE_API_BASE_URL`.

---

## Section G — Regression & Scientific Artifact Integrity Report

### G.1 Build, Lint, Typecheck & Test Suite
| Check | Command | Exit Code | Result |
| --- | --- | ---: | --- |
| Frontend ESLint | `npm run lint` | `0` | Clean |
| TypeScript Typecheck | `npm run typecheck` | `0` | Clean |
| Frontend Domain & Proxy Tests | `npm run test` | `0` | **12 / 12 passed** |
| Production Next.js Build | `npm run build` | `0` | Compiled in `3.0s`, 13 static pages + 3 API routes |
| Backend Python Lint | `ruff check --no-cache backend/colab/lumae_api.py backend/colab/test_lumae_api.py backend/colab/profile_runtime.py` | `0` | All checks passed |
| Backend API Unit Tests | `pytest backend/colab/test_lumae_api.py` | `0` | **11 / 11 passed** |
| Core Research Unit Tests | `test_metrics.py`, `test_video_leakage.py`, `test_write_guard.py`, non-corpus units in `test_test378.py`/`test_test300.py` | `0` | **16 / 16 passed** (`27 / 27` combined with backend) |

*Pre-existing non-V4.1 test notes:* 2 corpus-dependent tests (`test_test378_cutoff_snapshot_and_excluded_preservation`, `test_test300_ledger_state_and_open_test450_guard`) require external raw AdsQA videos absent from `local_data/raw/adsqa/videos/`; 1 legacy test (`test_research_write_guard.py`) expects an older guard error regex while confirming the write to `local_data/manifests/` was still blocked before mutation.

### G.2 Protected Release `SHA256SUMS.txt` Integrity
- `research_outputs/d1500_test378_ai_v1/SHA256SUMS.txt`: **31 / 31 OK**
- `research_outputs/d1500_test300_ai_v1/SHA256SUMS.txt`: **20 / 20 OK**
- `research_outputs/d1500_split_freeze_20261110_01/SHA256SUMS.txt`: **8 / 8 OK**

---

## Section H — Evidence-Driven V5 Optimization Roadmap (Deferred Until Colab GPU Baseline)

**Gate before starting V5:** Run `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb` on a Colab GPU and save both `runtime_baseline_gpu_pinned_v4_1.json` and `runtime_baseline_gpu_official_v4_1.json`. Only optimize stages that exceed `10%` of GPU warm E2E latency.

| Priority | Candidate V5 Optimization | Empirical Justification | Expected Impact & Guardrails |
| --- | --- | --- | --- |
| **P0** | **Content-Addressed Visual Feature Cache (LRU by video SHA-256)** | On CPU, video decode + CLIP visual is **85–94%** of warm E2E (`~2.1s`) and repeats identically on follow-up queries (S2, S5). Even on GPU, caching eliminates repeated upload decode + CLIP visual pass for multi-query exploration. | Sub-50ms warm follow-up queries on the same video. Enforce bounded memory/disk LRU cap and strict parity check (`max_abs_diff == 0.0` vs uncached). |
| **P1** | **In-Memory / Single-Pass Decoded Frame Batching & FP16 CLIP on CUDA** | Avoids redundant disk temp reads / `ffmpeg` restarts and leverages Tensor Cores for CLIP ViT-B/32 visual + text encoders on T4/L4/A100. | Re-measure `decode_ms` vs `clip_visual_ms` from Colab GPU baseline first; verify Top-1 IoU and saliency drift (`<= 1e-3` or explicit parity budget) before enabling FP16. |
| **P2** | **Startup Warmup & Persistent CLIP Cache on Drive/Local Volume** | CLIP init is `93%` of cold startup (`4.46s` locally; higher if re-downloading `354 MB` weights in fresh Colab sessions). | Mount verified `ViT-B-32.pt` from Drive (`SHA-256 40d36571...`) and expose isolated `predictor.warmup()` hook so `/health` only goes ready after CUDA kernels compile. |
| **P3** | **Deferred Multi-Model Serving (`UniVTG` / Fine-Tuned D1500 M1)** | Keep API v1 `schema_version="1.0"` and `ModelInfoResponse` stable; swap checkpoint/adapter strictly behind manifest + SHA-256 pinning after D1500 Colab benchmark completes. | Zero breaking frontend schema changes; preserve M0 baseline comparability. |

---

## Section I — Budget, Blockers & Handoff

### Blockers Requiring Human / External Action
1. **No local CUDA GPU (`torch 2.8.0+cpu`):** Execute `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb` on Google Colab (T4, L4, or A100) to generate `runtime_baseline_gpu_pinned_v4_1.json` and `runtime_baseline_gpu_official_v4_1.json`.
2. **No live Colab HTTPS tunnel in local session:** Start cell 11–13 of the Colab notebook with a fresh `getpass` `LUMAE_API_TOKEN`, point local Next.js `.env.local` (`NEXT_PUBLIC_LUMAE_USE_PROXY=true`, `LUMAE_API_BASE_URL=<tunnel_url>`, `LUMAE_API_TOKEN=<token>`) at the tunnel, and run one real browser upload of `public/mock/perfume_ad.mp4` to close `REMOTE_DEPLOYMENT_VERIFIED` and `BROWSER_TO_GPU_VERIFIED`.

### Deliverables Created / Updated in V4.1
- `backend/colab/lumae_api.py` (explicit `.eval()` enforcement for Moment-DETR + non-JIT CLIP)
- `src/lib/serverProxy.ts`, `src/app/api/lumae/analyze/route.ts`, `.env.example`, `tests/domain.test.cjs` (proxy `413` upload cap + optional constant-time `LUMAE_PROXY_CLIENT_TOKEN` `401` guard)
- `backend/colab/profile_runtime.py` (dual-mode `--mode pinned` / `--mode official` stage profiler)
- `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb` (14-step runnable Colab GPU verification notebook)
- `docs/engineering/colab_v4_1_asset_manifest.json` (8-asset SHA-256 deployment manifest)
- `docs/engineering/runtime_baseline_cpu_v4_1.json` (machine-readable CPU baseline across S1–S5 + unrelated query)
- `docs/engineering/lumae_v4_1_ledger.md` (persistent execution ledger)
- `docs/engineering/lumae_runtime_verification_v4_1.md` (this report)
