# LUMAE V4.1 — Runtime Verification & GPU Baseline Ledger

- **Execution Date:** 2026-12-03
- **Workspace:** `d:\DUT\Se07\CV\lumae` (branch `feat/ui_v1`, base commit `1aca6c5`)
- **Hardware / Runtime:** Local Windows workstation — `Python 3.13.2`, `torch 2.8.0+cpu` (`cuda=False`), 8 logical CPUs, `ffmpeg`/`ffprobe` installed, `Node.js v26.13.0`, Next.js `16.3.5` (Turbopack). No local NVIDIA GPU and no automated Google Colab / Drive credentials available in this environment.
- **Protected Artifacts Policy:** All sealed datasets (`d1500_test378_ai_v1`, `d1500_test300_ai_v1`, `d1500_split_freeze_20261110_01`), raw checkpoints, `local_data/`, `Source Code/`, and `E:\LUMAE` were treated as strictly read-only. Locked Test-378 videos were **never** used for profiling or debugging; only approved dev fixtures (`public/mock/perfume_ad.mp4`, `public/lumae-demo.mp4`) were used.

---

## Independent Acceptance Statuses

| Status Flag | Verdict | Evidence Summary |
| --- | --- | --- |
| `LOCAL_IMPLEMENTATION_PRESERVED` | `TRUE` | `npm run lint` (0), `npm run typecheck` (0), `npm run test` (12/12), `npm run build` (0), `ruff check` (0), `pytest backend/colab/test_lumae_api.py` (11/11), protected `SHA256SUMS.txt` manifests 100% intact (`31/31`, `20/20`, `8/8`). |
| `COLAB_PACKAGE_READY` | `TRUE` | Runnable 14-step notebook `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb`, stage-instrumented profiler `backend/colab/profile_runtime.py` (`--mode official` & `--mode pinned`), and SHA-256 asset manifest `docs/engineering/colab_v4_1_asset_manifest.json` created and verified. |
| `REAL_INFERENCE_VERIFIED` | `PARTIAL (CPU_VERIFIED / GPU_PENDING)` | Real `M0_pretrained.ckpt` (SHA-256 `ad5facec...`) + pinned Moment-DETR (`b7e553ac`) + pinned Moment-DETR custom CLIP ViT-B/32 (`40d36571...`) executed end-to-end on CPU across S1–S5 + unrelated query + live loopback FastAPI HTTP + frontend TypeScript contract decode (`FRONTEND_DECODE_OK`). Live Colab GPU execution via `run_on_video.run.MomentDETRPredictor` remains pending user Colab run. |
| `GPU_BASELINE_ESTABLISHED` | `FALSE (BLOCKED_NO_LOCAL_GPU)` | CPU-only empirical baseline saved at `docs/engineering/runtime_baseline_cpu_v4_1.json`. GPU latency/VRAM baseline requires running the Colab notebook on T4/L4/A100 (`--mode official --device cuda --warmup 5 --repeats 10`). |
| `REMOTE_DEPLOYMENT_VERIFIED` | `FALSE (BLOCKED_NO_COLAB_RUNTIME)` | Live loopback authenticated FastAPI + fault injection verified locally (`401`, `200`, `400`, `413`, `504` -> `503` -> `200`). Live Colab HTTPS tunnel deployment requires Colab execution. |
| `BROWSER_TO_GPU_VERIFIED` | `FALSE (BLOCKED_NO_COLAB_RUNTIME)` | Server proxy auth (`401 PROXY_AUTH_REQUIRED`), upload cap (`413 VIDEO_TOO_LARGE`), zero client bundle secret leaks, and live FastAPI -> `src/lib/lumaeApi.ts` decode verified locally; live browser-to-Colab-GPU round-trip awaits Colab tunnel URL. |
| `V5_READY` | `CONDITIONAL_PENDING_GPU_BASELINE` | Bottleneck hypothesis strongly supported on CPU (`85–89%` video decode + CLIP visual, `0.8%` Moment-DETR forward), but V5 implementation MUST wait until Colab GPU baseline JSON confirms GPU stage proportions and VRAM peaks. |
| `PARTIAL_WITH_BLOCKERS` | `TRUE` | External environment blockers: no local CUDA GPU and no non-interactive Colab/Drive runtime access. |

---

## Phase & Verification Log

| Phase | Action / Command | Outcome | Evidence / Notes |
| --- | --- | --- | --- |
| A — Serving Compatibility | Audited `M0_pretrained.ckpt`, pinned upstream `b7e553ac`, pinned `run_on_video/clip`, `ViT-B-32.pt`, dev MP4s | `PASS` | Confirmed `weights_only=True` + `safe_globals([argparse.Namespace])` loads `M0_pretrained.ckpt`; identified upstream non-JIT CLIP train-mode bug (`run_on_video/clip/clip.py:113-117`) and `ffmpeg.probe` silent-dict failure (`data_utils.py:137-140`). |
| A — Minimal Fixes | Patched `backend/colab/lumae_api.py` (`.eval()` on Moment-DETR + CLIP) and `src/lib/serverProxy.ts`, `src/app/api/lumae/analyze/route.ts`, `.env.example`, `tests/domain.test.cjs` (proxy `413` cap + optional `LUMAE_PROXY_CLIENT_TOKEN` `401` via named `timingSafeEqual` import) | `PASS` | Fixed Node CJS loader compatibility (`import { timingSafeEqual } from "node:crypto"`). |
| B — Colab Package | Created `backend/colab/profile_runtime.py`, `backend/colab/LUMAE_V4_1_Colab_GPU_Verification.ipynb`, `docs/engineering/colab_v4_1_asset_manifest.json` | `PASS` | Asset manifest SHA-256 hashes refreshed after final `ruff` cleanup (`8/8` assets verified on disk). |
| C & D — Real Inference & Profiling (CPU) | `python -m backend.colab.profile_runtime --mode pinned --device cpu --warmup 1 --repeats 3 --output docs/engineering/runtime_baseline_cpu_v4_1.json` | `PASS (CPU-ONLY)` | Exit `0`. Real Moment-DETR + CLIP ViT-B/32 outputs across S1–S5 + unrelated query; `deterministic_top1=true` across all warm runs; S1 warm median `2461.34 ms` (`clip_visual=1534.89 ms`, `tef_and_forward=19.21 ms`). |
| E — Live HTTP + Real Model + Fault Injection | Loopback `uvicorn` + `PinnedPredictorAdapter` + `LUMAE_API_TOKEN` + `LUMAE_REQUIRE_AUTH_ALL=1` | `PASS (LOCAL LOOPBACK)` | `/health` `200`; unauth `/api/v1/model` & `/api/v1/analyze` `401 AUTH_REQUIRED`; real S3 `/api/v1/analyze` `200` (`6714.2 ms`, 3 queries, `hook=detected`); corrupt MP4 `400`; oversized upload `413 VIDEO_TOO_LARGE`; timeout `504` -> `/health` `503` + concurrent `503 WORKER_UNHEALTHY` -> recovery `200`. |
| E — Frontend Contract Decode | Decoded live FastAPI `/api/v1/model` & `/api/v1/analyze` JSON through `src/lib/lumaeApi.ts` (`parseModelInfoResponse`, `parseAnalysisResponse`) | `PASS` | `FRONTEND_DECODE_OK`: 3 predictions, 13 raw saliency scores, `hook_status=detected`, `durationSeconds=25`. |
| F — Security Bundle Audit | Scanned `.next/static/**/*.js` for `LUMAE_*` env references | `PASS` | Only `NEXT_PUBLIC_LUMAE_*` keys present; zero occurrences of `LUMAE_API_TOKEN`, `LUMAE_PROXY_CLIENT_TOKEN`, or non-public `LUMAE_API_BASE_URL`. |
| G — Build, Lint & Tests | `npm run lint`, `npm run typecheck`, `npm run test`, `npm run build`, `ruff check`, `pytest backend/colab/test_lumae_api.py` | `PASS` | All 6 commands exited `0` (`12/12` JS tests, `11/11` backend Python tests, Next.js production build clean). |
| G — Research Regression & Integrity | Targeted research pytest + `SHA256SUMS.txt` verification | `PASS (WITH PRE-EXISTING CORPUS NOTES)` | `SHA256SUMS.txt`: `d1500_test378_ai_v1` `31/31`, `d1500_test300_ai_v1` `20/20`, `d1500_split_freeze_20261110_01` `8/8`. Core non-corpus tests (`test_metrics` 5/5, `test_video_leakage` 4/4, `test_write_guard` 2/2, `test_lumae_api` 11/11, unit tests in `test_test378`/`test_test300` 5/5) = `27/27` passed; 3 pre-existing failures are external raw MP4 absence (`local_data/raw/adsqa/videos/...`) and legacy guard-message regex mismatch in `test_research_write_guard.py` (write was still blocked). |
