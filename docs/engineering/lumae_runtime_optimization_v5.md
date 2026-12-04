# LUMAE V5 — Adaptive Budget-Aware AI Runtime Optimization Report

- **Date:** 2026-12-04
- **Repository:** `d:\DUT\Se07\CV\lumae` (branch `feat/ui_v1`, base commit `6d050ad`)
- **Scope:** Wave 3A — AI runtime decomposition, query-independent visual feature reuse, bounded in-process caching, numerical parity validation, interleaved CPU benchmarking, and separately versioned Colab GPU verification packaging.
- **Evidence Boundary:** All local performance and numerical parity results were measured on **CPU (`Python 3.13.2`, `torch 2.8.0+cpu`, 8 CPUs, `cuda=False`)** using real `M0_pretrained.ckpt` (SHA-256 `ad5facec...`), pinned Moment-DETR (`b7e553ac`), pinned custom CLIP ViT-B/32 (`40d36571...`), and approved dev MP4 fixtures (`public/mock/perfume_ad.mp4`, `public/lumae-demo.mp4`). **GPU latency, GPU VRAM, GPU parity, remote Colab deployment, and browser-to-GPU workflow remain UNVERIFIED** pending Colab execution of `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb`.

---

## Independent Completion Statuses

| Status Flag | Verdict | Evidence |
| --- | --- | --- |
| `RUNTIME_DECOMPOSITION_VERIFIED` | **TRUE** | End-to-end ingress-to-serialization execution map verified from source (`lumae_api.py`, `data_utils.py`, `model.py`, `profile_runtime.py`) and invocation counters. |
| `FEATURE_REUSE_IMPLEMENTED` | **TRUE** | Thin serving adapter `CachedMomentDETRAdapter` (`backend/colab/runtime_adapter.py`) integrated into `backend/colab/lumae_api.py` with streaming upload SHA-256 and zero global monkey-patching. |
| `BOUNDED_CACHE_VERIFIED` | **TRUE** | `VisualFeatureCache` (`backend/colab/feature_cache.py`) enforces versioned content-addressed keys, monotonic TTL, LRU eviction, entry cap, accounted-byte cap, oversized rejection, non-finite rejection, tensor immutability, and auth-scope isolation (`16/16` pytest passed). |
| `NUMERICAL_PARITY_CPU_VERIFIED` | **TRUE** | Pre-declared CPU `float32` tolerance `atol=0.0, rtol=0.0` passed across P1–P3 (`runtime_parity_cpu_v5.json`, `all_passed=true`, `0.0` max abs diff across spans, confidences, and raw saliency including negative values). |
| `CPU_SPEEDUP_MEASURED` | **TRUE** | Interleaved `n=10` CPU benchmarks (`runtime_baseline_cpu_v5.json` vs `runtime_optimized_cpu_v5.json`): **`19.27×`** (B2 diff query), **`20.08×`** (B3 repeat query), **`10.64×`** (B4 3-query), **`18.33×`** (B6 30s video), **`17.30×`** (B7 renamed bytes), and **`7.24×`** end-to-end live loopback HTTP (B8). |
| `LOCAL_INTEGRATION_PRESERVED` | **TRUE** | `npm run lint`, `npm run typecheck`, `npm run test` (`12/12`), `npm run build`, `ruff check`, and `pytest backend/colab` (`16/16`) all pass; API v1 schema `1.0` preserved. |
| `SECURITY_REGRESSION_PASSED` | **TRUE** | Auth never bypassed by cache (`401 AUTH_REQUIRED`), cross-token cache isolation verified, `/api/v1/diagnostics` auth-protected, `/health` leaks no private details, `.next/static` has zero server-secret leaks, timeout/worker ownership/temp cleanup preserved. |
| `PROTECTED_ASSETS_PRESERVED` | **TRUE** | Sealed `SHA256SUMS.txt` manifests intact (`31/31`, `20/20`, `8/8`); all V4.1 baseline/notebook/manifest files verified untouched via `git status`. |
| `COLAB_V5_PACKAGE_READY` | **TRUE** | Separately versioned `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb`, `backend/colab/benchmark_v5.py`, and 13-asset `docs/engineering/colab_v5_asset_manifest.json` verified on disk. |
| `NUMERICAL_PARITY_GPU_VERIFIED` | **NOT VERIFIED** | Blocked: no local CUDA GPU; requires running `LUMAE_V5_Colab_Runtime_Optimization.ipynb` Step 7. |
| `GPU_SPEEDUP_MEASURED` | **NOT VERIFIED** | Blocked: no local CUDA GPU; no GPU benchmark JSON fabricated. |
| `REMOTE_DEPLOYMENT_VERIFIED` | **NOT VERIFIED** | Blocked: live Colab HTTPS tunnel deployment requires Colab runtime. |
| `BROWSER_TO_GPU_VERIFIED` | **NOT VERIFIED** | Blocked: awaits live browser upload against Colab HTTPS tunnel via Next.js server proxy. |
| `V5_LOCAL_COMPLETE` | **TRUE** | All locally executable Wave 3A architecture, parity, security, regression, benchmark, and Colab-packaging gates passed. |
| `V5_FULLY_VERIFIED` | **FALSE** | Cannot be TRUE until the four Colab GPU / remote deployment statuses above are verified on live GPU hardware. |
| `PARTIAL_WITH_BLOCKERS` | **TRUE** | External infrastructure blockers only (absence of local CUDA GPU and non-interactive Colab/Drive session). |

---

## A. Executive Verdict

- **Overall Implementation Status:** **V5 Local Complete — Adoption Recommended (CPU Verified; GPU Gated).**
- **Optimization Decision:** Implemented **Option B (Thin Serving Adapter + Bounded Versioned Visual Feature Cache)** in `backend/colab/feature_cache.py` and `backend/colab/runtime_adapter.py`, integrated cleanly into `backend/colab/lumae_api.py` with single-pass streaming SHA-256 hashing during upload.
- **Measured Benefits (CPU, Interleaved Real Model):**
  - Repeated-query internal inference latency dropped by **`90.6%–95.0%`** (**`10.64×–20.08×`** speedup across B2, B3, B4, B6, B7), eliminating `100%` of redundant `ffmpeg` decoding and CLIP ViT-B/32 visual encoding (`decode_visual_invocations = 0` on every warm hit).
  - Live authenticated loopback HTTP round-trip latency dropped from **`2087.14 ms` to `288.32 ms`** (**`7.24×`** speedup, `86.2%` reduction), and concurrent duplicate requests for identical video content (B8) incurred only **`1` visual extraction total** instead of `2`.
  - Exact bit-identical numerical parity (**`max_abs_diff = 0.0`**) across spans, confidences, proposal ordering, and raw saliency (including negative values).
  - Cache lookup overhead is **`0.14–0.18 ms`** median (`< 0.01%` of uncached request time); per-video memory footprint is **`26.0 KiB`** (25s) to **`30.0 KiB`** (30s), capped at `<= 150 KiB` for max-length 150s videos.
- **Recommended Runtime Configuration:**
  - `LUMAE_FEATURE_CACHE_ENABLED=true` (safe to enable by default on CPU; re-verify parity & speedup on Colab GPU via Step 7 before promoting GPU serving).
  - `LUMAE_FEATURE_CACHE_MAX_ENTRIES=64`, `LUMAE_FEATURE_CACHE_MAX_BYTES=67108864` (`64 MiB`), `LUMAE_FEATURE_CACHE_TTL_S=1800` (`30 min`).
- **Unresolved Blockers:** Live Colab GPU parity, GPU latency/VRAM measurement, authenticated Colab HTTPS tunnel deployment, and browser-to-GPU smoke verification.

---

## B. Runtime Architecture

### Original vs Optimized Execution Flow

```mermaid
flowchart LR
    subgraph Original["Original V4 / V4.1 Pipeline (Per Request)"]
        A1["HTTP POST /api/v1/analyze"] --> A2["Auth + Query Validate + Upload Write"]
        A2 --> A3["ffprobe Metadata & Duration Check"]
        A3 --> A4["Single Worker: ffmpeg Decode + Preprocess"]
        A4 --> A5["CLIP ViT-B/32 Visual Encode (86-91% CPU)"]
        A5 --> A6["CLIP Text Encode + TEF + Moment-DETR"]
        A6 --> A7["Adapt + Interpret + JSON Serialize"]
    end

    subgraph Optimized["V5 Optimized Pipeline (Visual Feature Reuse)"]
        B1["HTTP POST /api/v1/analyze"] --> B2["Auth -> auth_scope_id + Streaming Upload + Inline SHA-256"]
        B2 --> B3["ffprobe Metadata & Duration Check"]
        B3 --> B4["Single Worker: Fingerprint Key Lookup"]
        B4 -->|Cache HIT| B5["Clone Immutable CPU float32 (T, 512) Tensor (~0.15ms)"]
        B4 -->|Cache MISS| B6["ffmpeg Decode + Preprocess + CLIP Visual -> Validate & Store"]
        B5 --> B7["Move to Device + L2 Norm + TEF + CLIP Text + Moment-DETR"]
        B6 --> B7
        B7 --> B8["Adapt + Interpret + JSON Serialize + Unlink Temp MP4"]
    end
```

### Key Architectural Invariants
- **Feature Extraction Boundary:** Raw CLIP visual features `(T, 512)` produced by `ClipFeatureExtractor.encode_video()` / pinned `clip_model.encode_image()` are **strictly query-independent and grounding-checkpoint-independent**.
- **Within-Request Multi-Query Sharing:** Already native in both `MomentDETRPredictor` and `PinnedMomentDETRRunner` (`decode_visual = 1`, batched text encode & batched Moment-DETR forward across `n_q` queries) — preserved untouched.
- **Worker Ownership & Concurrency Safety:** `ModelRuntime`'s existing 1-thread `ThreadPoolExecutor(max_workers=1)` serializes worker execution, so duplicate concurrent requests for identical video content naturally execute miss-then-hit with **`decode_visual_invocations = 1`** and zero per-key lock contention or deadlock risk. Temp files remain strictly worker-owned and unlinked in `_run_worker_job`'s `finally:` block.
- **Cache Lifecycle:** In-process `VisualFeatureCache` created per `ModelRuntime`, cleared automatically on `ModelRuntime.shutdown()`, and never touched by public `/health`.

---

## C. Bottleneck Analysis & Runtime Decomposition

Pre-change baseline reproduced on HEAD `6d050ad` (`v5_prechange_baseline_repro.json`, S1 warm median `1179.10 ms`, S3 3-query `1553.73 ms`, S4 30s `1751.31 ms`):

| Stage | Owning Module & Function | Dependency Class | Baseline CPU Latency (S1 Med) | Share of S1 | Reuse Eligibility | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- |
| Auth + Query Validate + Upload Write + Inline SHA-256 | `lumae_api.py:analyze` | Request-dependent | HTTP ingress (~15–25 ms loopback) | — | No (security & upload boundary) | Measured in B8 loopback |
| Metadata Probing (`ffprobe`) | `lumae_api.py:probe_video` | Video-dependent | `41.51 ms` | `3.5%` | Kept per-request (validates every upload) | Measured pre-change |
| Video Decoding (`ffmpeg` 0.5 FPS, 224×224 crop) | `data_utils.py:VideoLoader` / `runtime_adapter.py:_decode_video_ffmpeg_rgb24` | Video + Runtime-dependent | `314.65 ms` | `26.7%` | **YES (Cached via visual features)** | Measured pre-change |
| Frame Preprocessing (`/255`, CLIP mean/std) | `data_utils.py:Preprocessing` / `runtime_adapter.py` | Video + Runtime-dependent | `11.87 ms` | `1.0%` | **YES (Cached via visual features)** | Measured pre-change |
| CLIP ViT-B/32 Visual Encoding (`bsz=60`) | `data_utils.py:encode_video` / `runtime_adapter.py` | Video + Model(CLIP)-dependent | **`743.89 ms`** | **`63.1%`** | **YES (Primary Bottleneck)** | Measured pre-change |
| L2 Norm + `max_v_l=75` Cap + TEF Concat | `runtime_adapter.py:_ground_from_visual_features` | Video + Runtime-dependent | `< 0.2 ms` | `< 0.1%` | Recomputed cheaply on hit (keeps cache checkpoint-agnostic) | Measured in V5 |
| CLIP Text Encoding (batched across `n_q`) | `data_utils.py:encode_text` / `runtime_adapter.py:_encode_queries` | Query + Model(CLIP)-dependent | `53.36 ms` (1q) / `149.14 ms` (3q) | `4.5%` | No (query-dependent) | Measured pre-change |
| Moment-DETR Transformer Forward | `moment_detr/model.py:MomentDETR.forward` | Video + Query + Checkpoint | `6.70 ms` (1q) / `13.60 ms` (3q) | `0.6%` | No (query-dependent) | Measured pre-change |
| Span Decode + API Adapt + JSON Serialize | `runtime_adapter.py` + `lumae_api.py` | Request-dependent | `~1–5 ms` | `0.5%` | No | Measured pre-change |

*Note on GPU shift (hypothesis, NOT yet measured):* On Colab T4/L4/A100 CUDA, CLIP visual encoding will shrink dramatically relative to CPU `ffmpeg` decode (`~250–400 ms`), so caching visual features eliminates BOTH GPU CLIP visual encoding AND CPU `ffmpeg` decoding simultaneously.

---

## D. Implementation Register

| File | Change | Root Cause Addressed | Risk | Validation |
| --- | --- | --- | --- | --- |
| `backend/colab/feature_cache.py` | New bounded LRU + monotonic TTL + byte-capped + auth-scoped cache | Repeated video decode + visual CLIP encoding across requests | Low (isolated, feature-gated, defensive validation) | `ruff`, `test_feature_cache.py` |
| `backend/colab/runtime_adapter.py` | New thin `CachedMomentDETRAdapter` supporting official, pinned, two-stage, and pass-through predictors | Tight coupling of visual extraction & query grounding inside single `localize_moment()` call | Low (zero global monkey-patching, zero upstream edits) | `ruff`, `test_feature_cache.py` (exact `0.0` parity) |
| `backend/colab/lumae_api.py` | Streaming upload SHA-256, `auth_scope_id` from `verify_request_auth`, `CachedMomentDETRAdapter` wiring, cache clear on shutdown, auth-protected `GET /api/v1/diagnostics` | Double disk reads for hashing; lack of cross-token cache isolation; missing aggregate cache observability | Low (API v1 wire contract unchanged; legacy fake predictors pass through) | `ruff`, `pytest backend/colab` (`16/16`), live HTTP B8 |
| `.env.example` | Documented server-only `LUMAE_FEATURE_CACHE_*` bounds | Undocumented operational cache knobs | None | `.next/static` bundle secret scan |
| `backend/colab/test_feature_cache.py` | Comprehensive cache, concurrency, auth-isolation, fault, and real-CPU exact parity tests | Need automated verification of Phase I & Phase J gates | None | `pytest` (`5/5` new + `11/11` existing = `16/16`) |
| `backend/colab/benchmark_v5.py` | Interleaved CPU/GPU benchmark & numerical parity CLI (B1–B9 + HTTP B8) | Eliminate CPU load drift bias; produce reproducible V5 JSON artifacts without touching V4.1 `profile_runtime.py` | None | `ruff`, executed `--device cpu --repeats 10` |
| `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` | Separately versioned 11-step Colab GPU verification notebook | Reproducible GPU parity, VRAM, benchmark, and tunnel verification | None | Valid nbformat 4 JSON; hashes in `colab_v5_asset_manifest.json` |
| `docs/engineering/colab_v5_asset_manifest.json` | 13-asset SHA-256 deployment manifest | Verifiable Colab staging without invalidating V4.1 manifest | None | `13/13` local files verified on disk |

---

## E. Feature Cache Specification

- **Key Structure (`FeatureCacheFingerprint.canonical_key()`):** SHA-256 of canonical sorted JSON containing:
  `video_sha256`, `auth_scope_id`, `visual_encoder_id` (`"CLIP-ViT-B/32"`), `encoder_weights_id` (`40d36571...`), `preprocess_version` (`"clip_rgb24_norm_v1"`), `sampling_policy` (`"fps_short_video_guard_v1"`), `framerate` (`0.5`), `image_size` (`224`), `centercrop` (`True`), `norm_mean`, `norm_std`, `decoder_backend` (`"ffmpeg_rgb24_v1"`), `feature_dtype` (`"float32"`), `feature_schema_version` (`"v1"`).
  *Excludes:* filename, temp path, URL, query text, query intent, and Moment-DETR grounding checkpoint.
- **Cached Tensor Schema (`CachedVisualFeatures`):** 2D contiguous `torch.Tensor` `(T, 512)`, `device="cpu"`, `dtype=torch.float32`, `requires_grad=False`, validated non-empty & finite (`torch.isfinite().all()`).
- **Immutability:** `clone_features()` returns a detached clone on every hit (`~26 KiB` copy `< 0.01 ms`), preventing downstream mutation.
- **Byte Accounting vs Process RSS:** `accounted_bytes` sums `tensor.numel() * tensor.element_size()` (`26,624 B` for 25s Video A; `30,720 B` for 30s Video B; `<= 153,600 B` for 150s video). This bounds cached tensor payloads explicitly and is **distinct from total process RSS** (Python objects, allocator arenas, PyTorch/CLIP runtime memory).
- **Resource Limits (Defaults):** `LUMAE_FEATURE_CACHE_ENABLED=true`, `LUMAE_FEATURE_CACHE_MAX_ENTRIES=64`, `LUMAE_FEATURE_CACHE_MAX_BYTES=67108864` (`64 MiB`), `LUMAE_FEATURE_CACHE_TTL_S=1800` (`30 min`, monotonic clock).
- **Eviction & Oversized Handling:** Expired entries purged via `time.monotonic()`; LRU eviction (`OrderedDict.popitem(last=False)`) enforces entry and byte caps; entries exceeding `max_bytes` are rejected (`oversized_rejected += 1`) **without** evicting existing valid entries.
- **Concurrency:** Fine-grained `Lock()` held only during in-memory dict lookup/insert (never during decode or model compute); single-worker `ModelRuntime` prevents duplicate concurrent extraction.
- **Privacy & Isolation:** `auth_scope_id` (`scope_<sha256[:24]>` from presented bearer token, or `unauthenticated-local`) isolates callers; `stats()` and `GET /api/v1/diagnostics` never return hashes, tokens, filenames, or queries.
- **Disabled Behavior:** `LUMAE_FEATURE_CACHE_ENABLED=false` skips cache lookup and insertion completely (`cache_status="disabled"`), preserving baseline behavior identically.

---

## F. Numerical Parity Report (CPU Verified; GPU Pending)

Source: `docs/engineering/v5_benchmarks/runtime_parity_cpu_v5.json` (`torch 2.8.0+cpu`, `M0_pretrained.ckpt`, `ViT-B-32.pt`).
Pre-declared tolerance (set before inspecting optimized outputs): **`atol = 0.0, rtol = 0.0`** on CPU `float32`.

| Parity Case | Comparison | Max Span Diff | Max Conf Diff | Max Saliency Diff | Top-1 Match | Negative Saliency Preserved | Tolerance | Status |
| --- | --- | ---: | ---: | ---: | :---: | :---: | --- | :---: |
| **P1** (`perfume_ad.mp4`, 1q, `(13, 512)`) | Reference vs Adapter Disabled | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P1** (`perfume_ad.mp4`, 1q) | Reference vs Cache Cold (Miss) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P1** (`perfume_ad.mp4`, 1q) | Reference vs Cache Warm (Hit) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P2** (`perfume_ad.mp4`, 3q multi) | Reference vs Adapter Disabled | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P2** (`perfume_ad.mp4`, 3q multi) | Reference vs Cache Cold (Miss) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P2** (`perfume_ad.mp4`, 3q multi) | Reference vs Cache Warm (Hit) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P3** (`lumae-demo.mp4`, 30s, 1q, `(15, 512)`) | Reference vs Adapter Disabled | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P3** (`lumae-demo.mp4`, 30s, 1q) | Reference vs Cache Cold (Miss) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **P3** (`lumae-demo.mp4`, 30s, 1q) | Reference vs Cache Warm (Hit) | `0.0` | `0.0` | `0.0` | `true` | `true` | `0.0` | **PASS** |
| **GPU Parity (T4/L4/A100)** | Official `MomentDETRPredictor` vs Adapter | — | — | — | — | — | `atol=1e-5` | **NOT VERIFIED** |

---

## G. Performance Benchmark (CPU Interleaved; GPU Pending)

Sources: `docs/engineering/v5_benchmarks/runtime_baseline_cpu_v5.json` and `docs/engineering/v5_benchmarks/runtime_optimized_cpu_v5.json` (`warmup=2`, interleaved execution, raw samples preserved, zero outlier deletion).

- **Cold Model Startup (CPU):** `checkpoint_verify=36.10 ms`, `model_load=168.09 ms`, `clip_init=2848.06 ms`, `warmup=78.08 ms` (**Total `3130.33 ms`**).

### G.1 Internal Inference Benchmarks (CPU, Interleaved Baseline vs Cached)

| Scenario | Repeats | Baseline Med (Mean ± SD) ms | Optimized Med (Mean ± SD) ms | Speedup | Reduction | Decode+Visual Invocations (Base → Opt) | Cache Lookup Med | Accounted Cache Bytes | Status |
| --- | ---: | --- | --- | ---: | ---: | :---: | ---: | ---: | :---: |
| **B1** New video, 1q (cold cache) | 5 | `1755.69` (`1753.9 ± 147.3`) | `2004.66` (`1977.6 ± 270.7`) | `0.88×`\* | `-14.2%`\* | `5 → 5` | `0.18 ms` | `26,624 B` | **PASS** (lookup `<0.2ms`, CPU jitter within ~1 SD) |
| **B2** Same video, diff query (warm) | 10 | `1531.38` (`1711.4 ± 599.7`) | **`79.46`** (`93.2 ± 53.5`) | **`19.27×`** | **`94.8%`** | **`10 → 0`** | `0.14 ms` | `26,624 B` | **PASS** |
| **B3** Same video, repeat query (warm) | 10 | `1589.53` (`1773.7 ± 438.9`) | **`79.15`** (`95.2 ± 31.8`) | **`20.08×`** | **`95.0%`** | **`10 → 0`** | `0.15 ms` | `26,624 B` | **PASS** |
| **B4** Same video, 3 queries (warm) | 10 | `1930.07` (`1921.4 ± 215.0`) | **`181.32`** (`233.9 ± 135.5`) | **`10.64×`** | **`90.6%`** | **`10 → 0`** | `0.18 ms` | `26,624 B` | **PASS** |
| **B5** Diff video, same query (miss) | 5 | `1982.19` (`1962.3 ± 370.5`) | `2044.67` (`2052.3 ± 441.6`) | `0.97×` | `-3.2%` | `5 → 5` | `0.15 ms` | `30,720 B` | **PASS** (no false reuse) |
| **B6** Longer 30s video, 1q (warm) | 10 | `2065.22` (`2067.2 ± 127.8`) | **`112.66`** (`120.5 ± 22.5`) | **`18.33×`** | **`94.5%`** | **`10 → 0`** | `0.17 ms` | `30,720 B` | **PASS** |
| **B7** Same bytes, diff filename (warm) | 5 | `2467.10` (`2743.7 ± 640.6`) | **`142.61`** (`150.4 ± 23.5`) | **`17.30×`** | **`94.2%`** | **`5 → 0`** | `0.18 ms` | `26,624 B` | **PASS** |
| **B9** Alternating under `max_entries=1` | 4 | `2227.98` (`2259.4 ± 166.2`) | `2061.77` (`2031.8 ± 181.2`) | `1.08×` | `+7.5%` | `4 → 4` (`evictions=3`) | — | `30,720 B` | **PASS** (bounded eviction) |

*\*B1 cold-cache variance note:* Measured cache lookup + canonical key generation overhead on cold misses is only **`0.18 ms` (`0.15–0.26 ms`)**; the `1755.69` vs `2004.66 ms` difference on `n=5` falls within overlapping CPU scheduling variance (`raw_ms` `[1550.9..1966.6]` vs `[1633.9..2328.2]`).

### G.2 End-to-End Authenticated Loopback HTTP & Compute vs Network Transfer Separation (B8)

| Workload (`perfume_ad.mp4`, `4.65 MB`) | Uncached HTTP Med | Warm Cached HTTP Med | HTTP Speedup | Key Evidence |
| --- | ---: | ---: | ---: | --- |
| **B8 Concurrent Duplicate Pair (2 uploads)** | `~4174 ms` (est. 2× uncached) | **`2220.00 ms`** combined wall (`2217.44`, `2084.41 ms`) | **`~1.88×`** | Both HTTP `200`; `decode_visual_invocations = 1`, `grounding = 2`, `hits = 1`, `misses = 1`. |
| **Sequential HTTP (`n=5`, loopback)** | `2087.14 ms` (`2135.4 ± 140.1`) | **`288.32 ms`** (`344.3 ± 100.2`) | **`7.24×`** (`86.2%`) | Compute drop: `1531 → 79 ms`; remaining `~209 ms` is loopback `4.65 MB` upload + temp write + `ffprobe`. |
| **GPU Benchmark (Colab CUDA)** | — | — | **NOT VERIFIED** | Requires Colab execution (`--device cuda`). |

**Compute Savings vs Network Transfer Savings (Phase G Discovery):**
Inspected `src/lib/lumaeApi.ts:302-305` and `src/app/api/lumae/analyze/route.ts:34-41`: every follow-up query re-uploads the full MP4 via multipart `FormData`. Visual feature caching completely eliminates redundant **server-side compute** (`~1450–1950 ms` on CPU), but does **not** eliminate **network upload transfer** (only `~150 ms` on local loopback for `4.65 MB`, but `~40 s` for a `50 MB` MP4 over a `10 Mbps` home uplink to Colab).

---

## H. Reliability and Security Verification

All validation commands executed on 2026-12-04:

| Validation Command | Exit Code | Result | Coverage |
| --- | ---: | --- | --- |
| `npm run lint` | `0` | Clean | Frontend ESLint |
| `npm run typecheck` | `0` | Clean | TypeScript `tsc --noEmit` |
| `npm run test` | `0` | **12 / 12 passed** | Domain parsers, proxy auth/413, state machine, transport |
| `npm run build` | `0` | Clean (`2.1s` compile) | Production Next.js 16.3.5 Turbopack build |
| `ruff check --no-cache backend/colab/*.py` | `0` | All checks passed | `feature_cache.py`, `runtime_adapter.py`, `lumae_api.py`, `benchmark_v5.py`, tests |
| `python -m pytest backend/colab -p no:cacheprovider -q` | `0` | **16 / 16 passed** | 11 V4 FastAPI/security/timeout/429/413/weights_only tests + 5 V5 cache/concurrency/auth/exact-CPU-parity tests |
| `.next/static/**/*.js` secret scan | `0` | **`[]` (0 leaks)** | Verified zero occurrences of `LUMAE_API_TOKEN`, `LUMAE_PROXY_CLIENT_TOKEN`, `LUMAE_FEATURE_CACHE_*` |

**Security & Reliability Guarantees Verified:**
- Cache hit **never** bypasses `verify_request_auth()` (`401 AUTH_REQUIRED` verified after cache populated).
- Cross-token isolation verified via distinct `auth_scope_id` digests (no cross-caller cache hits or raw token storage).
- Oversized uploads (`413`), excessive/invalid queries (`400`), corrupt/overlong videos (`400`/`422`), queue saturation (`429`), timeout + worker ownership (`504` → `/health` `503` → recovery `200`), extraction exceptions (no cache entry created), non-finite tensors (`NaN`/`Inf` rejected), and temp MP4 cleanup (`lumae_*.mp4 == []`) all pass.

---

## I. Colab GPU Verification Package

- **Notebook:** `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb`
- **Asset Manifest:** `docs/engineering/colab_v5_asset_manifest.json` (`13/13` local assets SHA-256 verified)
- **CLI Harness:** `backend/colab/benchmark_v5.py`
- **Pinned Upstream:** `jayleicn/moment_detr` commit `b7e553ac3b0c898ee6b85e03ee507c064eab89ca`
- **Approved Checkpoint:** `M0_pretrained.ckpt` (SHA-256 `ad5facec03008800536466c7d33f9232c3db2b71a1bd445073957bd6f4d0edbf`)
- **Execution Sequence on Colab GPU (T4 / L4 / A100):**
  1. Run Steps 1–6 (GPU preflight, Drive mount, pinned `b7e553ac` clone, deps, SHA-256 verify, safe `weights_only=True` + `.eval()` check, `pytest`).
  2. Run Step 7 (`benchmark_v5.py --mode official --device cuda --warmup 5 --repeats 10 --out-dir /content/drive/MyDrive/CV_Lumae/v5_benchmarks --tag gpu`) to produce real `runtime_baseline_gpu_v5.json`, `runtime_optimized_gpu_v5.json`, and `runtime_parity_gpu_v5.json` with peak allocated & reserved VRAM.
  3. Optionally run Step 8 (`--mode pinned --device cuda --tag gpu_pinned`) for fine-grained `ffmpeg` vs GPU CLIP vs Moment-DETR breakdown.
  4. Run Steps 9–11 (interactive `getpass` token, authenticated `uvicorn` with feature cache enabled, cold-vs-warm `/api/v1/analyze` + `/api/v1/diagnostics` smoke check, optional `cloudflared` tunnel + local Next.js proxy browser smoke test).
- **Explicit GPU Safety Gate:** `autocast`, FP16, `torch.compile`, and GPU-resident feature caching remain **disabled** until Colab GPU measurements and parity tests justify and validate them.

---

## J. Protected Asset Integrity

- **Git State:** Root `D:/DUT/Se07/CV/lumae`, branch `feat/ui_v1`, base commit `6d050ad`, zero commits or history changes made.
- **V4.1 Artifacts Preserved Untouched:** `git status --short` confirmed zero modifications to `backend/colab/profile_runtime.py`, `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb`, `docs/engineering/colab_v4_1_asset_manifest.json`, `docs/engineering/runtime_baseline_cpu_v4_1.json`, `docs/engineering/lumae_runtime_verification_v4_1.md`, and `docs/engineering/lumae_v4_1_ledger.md`.
- **Sealed Dataset `SHA256SUMS.txt` Integrity:**
  - `research_outputs/d1500_test378_ai_v1/SHA256SUMS.txt`: **31 / 31 OK**
  - `research_outputs/d1500_test300_ai_v1/SHA256SUMS.txt`: **20 / 20 OK**
  - `research_outputs/d1500_split_freeze_20261110_01/SHA256SUMS.txt`: **8 / 8 OK**
- **Locked Test Set Protection:** Zero locked Test-378 / Test-450 videos accessed; only `public/mock/perfume_ad.mp4` and `public/lumae-demo.mp4` used.

---

## K. Budget, Coverage & Decisions

- **Workstream Focus:** Executed directly in the primary agent without unnecessary subagent fan-out because the runtime surface (`lumae_api.py`, `data_utils.py`, `model.py`, `profile_runtime.py`) was compact and inspectable in two targeted read batches, preserving budget for interleaved `n=10` CPU benchmarking and full parity/security validation.
- **Abandoned Low-Value / Premature Changes:**
  - *Per-key single-flight lock table:* Unnecessary given `ModelRuntime`'s single-worker executor (verified empirically in B8: `decode_visual_invocations = 1`).
  - *Multi-query text/grounding batching rewrite:* Already batched in existing predictor.
  - *GPU FP16 / `torch.compile` / GPU-resident cache:* Deferred until Colab GPU baseline JSON exists.
- **Remaining Uncertainties:** Actual Colab T4/L4/A100 `ffmpeg` decode vs CLIP CUDA stage share and peak VRAM under repeated multi-video load.

---

## L. Next-Wave Handoff (Wave 3B Recommendations — Deferred)

1. **Immediate Prerequisite (Manual Colab Run):** Execute `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` on Colab GPU to produce `runtime_baseline_gpu_v5.json`, `runtime_optimized_gpu_v5.json`, and `runtime_parity_gpu_v5.json` and close the 4 GPU/remote statuses.
2. **Wave 3B-1 — Non-Breaking Session Video Handle (Upload Reuse):** Add optional `POST /api/v1/videos` returning an opaque, random, auth-scoped `video_handle` (bound to `auth_scope_id` + TTL, never exposing raw SHA-256 as a credential) and optional `video_handle` field on `POST /api/v1/analyze` (while preserving multipart `video` for API v1 compatibility). Eliminates multi-second WAN MP4 re-uploads for follow-up queries on the same video.
3. **Wave 3B-2 — GPU-Measured Precision / Decode Tuning (Only if Colab Baseline Justifies):** If Colab `--mode pinned` shows GPU CLIP visual encoding still dominates cold-miss latency, evaluate FP16 CLIP behind a strict parity gate (`atol <= 1e-3`); if CPU `ffmpeg` decode dominates cold misses on GPU, evaluate hardware decode (`nvdec`) or single-pass pipe optimization.
4. **Wave 4 — UniVTG / Fine-Tuned D1500 Checkpoint Serving:** Only after D1500 Colab model training & evaluation complete; plug in behind the same `CachedMomentDETRAdapter` / manifest + SHA-256 pinning contract without breaking API v1.
