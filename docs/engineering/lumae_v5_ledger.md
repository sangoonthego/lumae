# LUMAE V5 — Adaptive Budget-Aware AI Runtime Optimization Ledger

- **Execution Date:** 2026-12-04
- **Workspace:** `d:\DUT\Se07\CV\lumae` (`feat/ui_v1`, base commit `6d050ad`)
- **Hardware / Runtime:** Local Windows 11 workstation — `Python 3.13.2`, `torch 2.8.0+cpu` (`cuda=False`), 8 logical CPUs, `ffmpeg`/`ffprobe`, `Node.js v26.13.0`, Next.js `16.3.5` (Turbopack). No local NVIDIA GPU and no non-interactive Colab/Drive runtime access.
- **V4.1 GPU Baselines Check:** `runtime_baseline_gpu_pinned_v4_1.json` and `runtime_baseline_gpu_official_v4_1.json` are absent -> proceeded with full CPU-verifiable implementation and preserved GPU verification behind explicit Colab V5 gates.
- **Protected Assets Policy:** Zero mutations to `research_outputs/d1500_*`, `d1000_*`, `p0`–`p21`, `Source Code/`, `local_data/`, `E:\LUMAE`, or any V4.1 artifacts (`profile_runtime.py`, `LUMAE_V4_1_Colab_GPU_Verification.ipynb`, `colab_v4_1_asset_manifest.json`, `runtime_baseline_cpu_v4_1.json`, `lumae_runtime_verification_v4_1.md`, `lumae_v4_1_ledger.md`).

---

## Verified Assumptions & Decisions

1. **Bottleneck Confirmed Before Optimization:** Reproduced V4.1 baseline on HEAD `6d050ad` (`v5_prechange_baseline_repro.json`): warm S1–S5 CPU latency is `86.0%–91.1%` video decode + preprocess + CLIP visual encoding, while Moment-DETR forward is `0.57%–0.88%` (`6.5–13.6 ms`).
2. **Within-Request Multi-Query Sharing Already Present:** Both `run_on_video.run.MomentDETRPredictor` and `PinnedMomentDETRRunner` already encode visual features once per multi-query request and batch text + Moment-DETR forward across `n_q` queries (`decode_visual_invocations = 1`, `grounding_invocations = 1`). No speculative text/grounding re-batching was needed or added.
3. **Architecture Choice — Option B (Thin Serving Adapter):** Implemented `CachedMomentDETRAdapter` (`backend/colab/runtime_adapter.py`) + `VisualFeatureCache` (`backend/colab/feature_cache.py`). Supports official `MomentDETRPredictor`, `PinnedMomentDETRRunner`, two-stage test predictors, and transparent pass-through for legacy fakes — zero global monkey-patching and zero upstream modifications.
4. **Cached Representation:** Detached, contiguous, immutable CPU `float32` raw CLIP visual features `(T, 512)` (`26.0 KiB` for 25s Video A; `30.0 KiB` for 30s Video B; `<= 150 KiB` for max 150s video). Checkpoint-independent (excludes Moment-DETR weights from key), returns `.clone()` on hit to prevent downstream mutation.
5. **Streaming Content Hashing:** `backend/colab/lumae_api.py` computes video SHA-256 inline during the 1 MiB chunked upload write (single pass, zero extra disk read).
6. **Single-Worker Concurrency Safety:** `ModelRuntime`'s existing `ThreadPoolExecutor(max_workers=1)` naturally serializes duplicate concurrent requests so Request 1 populates the cache and Request 2 hits (`decode_visual_invocations = 1` across concurrent pair B8) without per-key locks or deadlock risk.
7. **Privacy & Auth Isolation:** `verify_request_auth()` returns a non-reversible `auth_scope_id` (`scope_<sha256[:24]>` or `unauthenticated-local`) included in `FeatureCacheFingerprint`, preventing cross-token cache sharing. Public `/health` remains unchanged; aggregate cache counters live behind auth-protected `GET /api/v1/diagnostics`.
8. **Upload Reuse Deferred to Wave 3B:** Audited `src/lib/lumaeApi.ts` and `src/app/api/lumae/analyze/route.ts` — every follow-up query re-uploads the full MP4 (`4.65 MB` loopback adds `~209 ms` over `79 ms` compute; over 10 Mbps home uplink a `50 MB` MP4 would add `~40 s`). Documented non-breaking session-handle design for Wave 3B rather than expanding API v1 / persistence scope in V5.

---

## Files Modified & Created

| File | Action | Purpose |
| --- | --- | --- |
| `backend/colab/feature_cache.py` | Created | Bounded LRU + monotonic TTL + byte-capped + auth-scoped versioned visual feature cache |
| `backend/colab/runtime_adapter.py` | Created | Thin `CachedMomentDETRAdapter` supporting official, pinned, two-stage, and pass-through predictors |
| `backend/colab/lumae_api.py` | Modified | Integrated streaming upload SHA-256, `auth_scope_id`, `CachedMomentDETRAdapter`, safe cache clear on shutdown, and auth-protected `GET /api/v1/diagnostics` |
| `.env.example` | Modified | Documented optional server-side `LUMAE_FEATURE_CACHE_*` bounds |
| `backend/colab/test_feature_cache.py` | Created | Unit, TTL/LRU/byte-cap/oversized/NaN, immutability, auth-isolation, concurrency, and real-CPU `0.0`-diff numerical parity tests |
| `backend/colab/benchmark_v5.py` | Created | Interleaved CPU/GPU benchmark & numerical parity CLI (B1–B9 + live authenticated HTTP B8) |
| `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` | Created | Separately versioned 11-step Colab GPU parity, benchmark, VRAM, and deployment notebook |
| `docs/engineering/colab_v5_asset_manifest.json` | Created | 13-asset SHA-256 deployment manifest for V5 Colab execution |
| `docs/engineering/v5_benchmarks/runtime_parity_cpu_v5.json` | Created | Real CPU parity proof (`all_passed=true`, `atol=0.0`, `rtol=0.0` across P1–P3) |
| `docs/engineering/v5_benchmarks/runtime_baseline_cpu_v5.json` | Created | Interleaved uncached CPU baseline (`n=10` primary workloads, raw samples preserved) |
| `docs/engineering/v5_benchmarks/runtime_optimized_cpu_v5.json` | Created | Interleaved cached CPU benchmark (`n=10` primary workloads + B8 HTTP + B9 pressure) |
| `docs/engineering/lumae_runtime_optimization_v5.md` | Created | Final V5 engineering report (Sections A–L + 16 independent completion statuses) |

---

## Failed / Abandoned Hypotheses

- **Per-key single-flight lock table:** Evaluated and rejected as unnecessary complexity because `ModelRuntime`'s single-worker `ThreadPoolExecutor(max_workers=1)` already prevents duplicate concurrent visual extraction on the same video (empirically verified in B8: `decode_visual_invocations_total = 1` across 2 simultaneous HTTP uploads).
- **Query batching refactor:** Investigated and rejected because multi-query requests already share visual features (`decode_visual = 1`) and batch text + Moment-DETR forward in one pass.
- **FP16 / `torch.compile` / GPU-resident feature cache:** Explicitly deferred behind the Colab GPU baseline & parity gate (out of scope until GPU measurements exist).

---

## Remaining Blockers & Next Highest-Value Action

1. **External Blocker — No Local CUDA GPU / Colab Session:** GPU latency, GPU peak VRAM, GPU numerical parity, authenticated remote Colab deployment, and browser-to-GPU upload remain unverified until `backend/colab/LUMAE_V5_Colab_Runtime_Optimization.ipynb` is executed on Google Colab (T4/L4/A100).
2. **Next Highest-Value Action:** Run `LUMAE_V5_Colab_Runtime_Optimization.ipynb` Steps 1–11 on Colab GPU to generate `runtime_baseline_gpu_v5.json`, `runtime_optimized_gpu_v5.json`, and `runtime_parity_gpu_v5.json` and close the remaining 4 GPU/remote statuses.
