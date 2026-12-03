# LUMAE D1500 / Test-378 Final Dataset Report

## 1. Dataset overview

LUMAE studies *temporal grounding* in advertisement videos. Given a sentence describing an event, the system predicts the time interval in which the event occurs. `Dataset_Lumae_D1500_Final.zip` contains the annotations and metadata that identify the frozen dataset release `LUMAE_D1500_TEST378_AI_V1`. The dataset has **1,500 unique videos** and **1,728 queries**, with multiple queries for some test videos. Videos, embeddings, and models are distributed separately.

## 2. Dataset statistics

| Split | Unique videos | Queries | Purpose |
|---|---:|---:|---|
| Train | 1,200 | 1,200 | Fine-tuning |
| Validation | 150 | 150 | Checkpoint and hyperparameter selection |
| Test-378 | 150 | 378 | Final evaluation |
| **Total** | **1,500** | **1,728** | Frozen benchmark |

The counts were obtained directly from the three source JSONL files and checked again after extraction. The splits are disjoint by `qid` and `vid`. Test-378 combines the original 150 test queries with 228 additional queries on 114 existing test videos. Of the 150 test videos, 114 have three queries each and 36 have one each.

## 3. ZIP contents

```text
Dataset_Lumae_D1500_Final/
├── dataset/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test378.jsonl
├── manifests/
│   ├── split_manifest.json
│   ├── test378_feature_manifest.json
│   └── manifest.json
├── provenance/
│   └── provenance_test228.jsonl
└── DATASET_FREEZE_REPORT.md
```

- `train.jsonl`, `val.jsonl`, and `test378.jsonl` provide annotations for training, model selection, and final evaluation, respectively.
- `split_manifest.json` records membership and SHA-256 hashes for the original D1500 splits, including the original 150-query test split.
- `test378_feature_manifest.json` maps all 1,500 video IDs and 1,728 query IDs to external feature paths and specifies the embedding dimensions.
- `manifest.json` records the Test-378 release version, counts, checksums, and metadata for the added features.
- `provenance_test228.jsonl` contains 228 provenance records documenting AI generation and review for the additional test queries.
- `DATASET_FREEZE_REPORT.md` summarizes the freeze decision, validation checks, and scientific limitations.

## 4. Annotation schema and example

Each line in the three JSONL files is a JSON object. The core fields are `qid` (query ID), `vid` (video ID), `query` (event description), `duration` (video duration in seconds), and `relevant_windows` (a list of `[start, end]` intervals in seconds). Optional fields include `intent`, `metadata`, `original_id`, and `source`. The `relevant_clip_ids` and `saliency_scores` fields may be `null`. Use `relevant_windows` as the source of temporal labels. Preserve all intervals when a record contains multiple reference windows and follow the experiment evaluator's convention. Every record in this release has exactly one interval.

The example below shows the core fields of an actual added query from `test378.jsonl`.

```json
{"qid":"d1500_test450_ai_v1_lumae_ads_044b3e173355c26dc2a1dc439c590adc_1","vid":"lumae_ads_044b3e173355c26dc2a1dc439c590adc","query":"A close-up pans across a kitchen counter with raw steaks on a board, leafy greens and burger buns.","duration":55.402812,"relevant_windows":[[11.76,17.76]]}
```

Validation confirmed that `duration` is finite and positive for every record and that every interval satisfies `0 <= start <= end <= duration`. The archive preserves the original files byte for byte, including the stored annotation precision.

## 5. Dataset creation

Earlier Train and Validation records identify `adsqa` as their source, and some include AdsQA video references and original paths. The parent dataset `lumae_ads_d1500` has canonical SHA-256 `f386b4e3e3a717dbd151f67abdce71e6366123c760753b7687f766ade7b38e6a` and split seed `20261110`. The split manifest fixes `vid` and `qid` membership and designates Validation for model selection. The freeze report records 1,182 `AI_PSEUDO_LABELED` and 18 `HUMAN_GT` training labels, and 150 AI labels in Validation.

Test-378 retains the original Test-150 and adds 228 queries on 114 existing test videos. The provenance records and freeze report describe timestamped visual inspection, independent AI review, and a minimum agreement threshold of 0.70 temporal IoU. All added queries have AI review only. The freeze report records two exclusions from one video after a query exceeded the token limit. Packaging checks confirmed that the 228 provenance `qid` values match the added queries exactly. These checks establish traceability and structural consistency.

## 6. Using the dataset

Extract the archive with `python -m zipfile -e Dataset_Lumae_D1500_Final.zip .` or a standard ZIP utility. The following reader uses the Python standard library.

```python
import json
from pathlib import Path

root = Path("Dataset_Lumae_D1500_Final")

def load_jsonl(name):
    path = root / "dataset" / name
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

train = list(load_jsonl("train.jsonl"))
val = list(load_jsonl("val.jsonl"))
test = list(load_jsonl("test378.jsonl"))
sample = test[150]
print(sample["qid"], sample["vid"], sample["query"])
for start, end in sample["relevant_windows"]:
    print(f"GT: {start:.2f}–{end:.2f} seconds")

with (root / "manifests" / "test378_feature_manifest.json").open(encoding="utf-8") as stream:
    feature_index = json.load(stream)
print(feature_index["video"][sample["vid"]])
print(feature_index["text"][sample["qid"]])
```

Look up `vid` and `qid` in the feature manifest to join annotations to the frozen feature cache. Resolve the referenced paths against the separately restored cache. Obtain the original videos from an authorized source and map them by `vid`. Historical paths in the metadata may differ on another machine.

## 7. Training and evaluation

Use Train-1200 for fine-tuning, Val-150 for checkpoint and hyperparameter selection, and Test-378 for final evaluation of locked configurations. The Moment-DETR recipe at `research_outputs/d1500_test378_ai_v1/configs/moment_detr_d1500_recipe.json` records seed `42`, selection on Validation by `R1@0.5` with `mIoU` as the tiebreaker, and `test_used_for_selection: false`. The experiment protocol specifies seeds `42`, `123`, and `2026`. Per-seed logs and results are separate research artifacts.

The feature contract specifies CLIP ViT-B/32 with 512-dimensional cached video and text embeddings. The model pipeline appends two Temporal Endpoint Features (TEF) to the cached video embeddings to produce 514-dimensional inputs. The recipe uses two-second clips. Running Moment-DETR or UniVTG requires the matching features, model code, checkpoints, and evaluator. At the time of the dataset freeze, the freeze report recorded Moment-DETR as ready for Colab and listed checkpoint and adapter checks as pending for UniVTG.

Temporal intersection over union (tIoU) divides the overlap of a predicted and reference interval by the length of their union. `R1@0.5` and `R1@0.7` report the share of queries whose top-ranked prediction reaches the corresponding tIoU threshold. MR-mAP aggregates moment retrieval average precision across the evaluator's tIoU thresholds. `mIoU` averages tIoU. Use the original evaluator and query aggregation rules for comparable results.

## 8. Dataset integrity

Source A is `research_outputs/d1500_test378_ai_v1/packages/lumae_colab_benchmark.zip`. Source B is `research_outputs/d1500_test378_ai_v1/packages/lumae_test378_incremental.zip`. The first column lists paths relative to `Dataset_Lumae_D1500_Final/`. Sizes are uncompressed. `PASS` indicates that the extracted member matches the source member's SHA-256. The three splits also match their expected frozen checksums.

| ZIP member | Source member | Bytes | SHA-256 | Result |
|---|---|---:|---|---|
| `dataset/train.jsonl` | A:`dataset/train.jsonl` | 5,504,920 | `dfae4bb52d9f0366ae08eef1e386e441941946b84094726a011ef9c0d3eb698f` | PASS |
| `dataset/val.jsonl` | A:`dataset/val.jsonl` | 722,706 | `de937c59a67d548d9b3f2a2819072ff5af84acd1a70acda014033d6628723f0f` | PASS |
| `dataset/test378.jsonl` | B:`dataset/test378.jsonl` | 799,043 | `660c02ac018aeff1b1903f3b153412c7903f083a8d2494b6946867390d7b8bbd` | PASS |
| `manifests/split_manifest.json` | A:`dataset/split_manifest.json` | 330,799 | `54ea2fdc60e01da426a7104c0f8792e8d19ae29a1368634c47f22313c8d9e6e9` | PASS |
| `manifests/test378_feature_manifest.json` | B:`manifests/test378_feature_manifest.json` | 457,958 | `f8c21fecaf02ea36d9ab9031ba8bf5859a0ae5e77525e9453503f98e62f7df60` | PASS |
| `manifests/manifest.json` | B:`release/manifest.json` | 82,374 | `23029a44fb17fbd0f23a9a741b86cfd6d8b5dfa17c0d98b35aa83fb3101319bd` | PASS |
| `provenance/provenance_test228.jsonl` | B:`provenance/provenance_test228.jsonl` | 566,306 | `c2fd0160e1313fff475e25f29dc1c28ffa464a5bf1ff7b7ef0133b62b888e872` | PASS |
| `DATASET_FREEZE_REPORT.md` | B:`DATASET_FREEZE_REPORT.md` | 4,037 | `c90d36d83b56b0aa96681a4ef96ee73be71cc9cd713e3f37a3b59993760644c1` | PASS |

The final ZIP is **1,440,523 bytes** with SHA-256 `eb88859189b337d01da1f40ca82d41bd997c0d37517f131111f81d03daef5809`.

The source archives and final ZIP passed CRC checks with `testzip`. The final ZIP contains exactly eight unique members with safe paths and allowed file types. Extraction into a temporary directory confirmed each member's hash and the JSONL counts. The splits have disjoint query and video IDs, and all durations and intervals passed validation. Direct copies of five release files also matched their counterparts in Source B. No structural issues were found in these checks. Assessing visual accuracy requires reviewing the underlying video.

## 9. Scientific limitations and risks

Most annotations are pseudo-ground truth. AI generated and reviewed all 228 added test queries without human verification. The generation model, choice of temporal boundaries, and interpretation of events may introduce bias. Distinct video IDs can still belong to the same campaign or represent near-duplicate footage or alternate edits. The split manifest records `campaign_independence: UNVERIFIED` and includes a list of near-duplicate warnings. Account for these limitations when interpreting generalization results.

The 378 test queries are clustered within 150 videos. Of these, 114 videos contribute three queries each and 36 contribute one each. Report both the query and video counts, and use a **video-clustered bootstrap** for confidence intervals to account for correlated queries. The split manifest flags the historical Test-30 subset as `LEGACY_TEST30_PREVIOUSLY_USED`, which limits claims about Test-378 as a previously unseen holdout. The ZIP provides Test-378 as the sole official test file.

## 10. Reproducibility

The original D1500 split manifest (`split_manifest.json`, seed `20261110`) identifies the preserved Train, Validation, and Test-150 data. The Test-378 release manifest and freeze report document the expansion and the `CLIP_VIT_B32_B7E553AC` feature index. The release manifest records the Test-378 SHA-256 `660c…8bbd` and references the original Train and Validation checksums. The freeze report identifies source commit `f2c532decbe47448ad28ee3c82881f412893c469`. To reproduce the experiments, restore the separate Moment-DETR recipe, evaluator, features, and checkpoints and use the Validation selection policy recorded in the recipe.

Run the following commands in Windows PowerShell from the directory containing the ZIP.

```powershell
python -m zipfile -t .\Dataset_Lumae_D1500_Final.zip
(Get-FileHash -Algorithm SHA256 .\Dataset_Lumae_D1500_Final.zip).Hash.ToLower()
```

After extraction, use the Python standard library to verify the three split checksums.

```python
from hashlib import sha256
from pathlib import Path

root = Path("Dataset_Lumae_D1500_Final/dataset")
expected = {
    "train.jsonl": "dfae4bb52d9f0366ae08eef1e386e441941946b84094726a011ef9c0d3eb698f",
    "val.jsonl": "de937c59a67d548d9b3f2a2819072ff5af84acd1a70acda014033d6628723f0f",
    "test378.jsonl": "660c02ac018aeff1b1903f3b153412c7903f083a8d2494b6946867390d7b8bbd",
}
for name, digest in expected.items():
    assert sha256((root / name).read_bytes()).hexdigest() == digest, name
print("Three frozen split hashes verified")
```

## 11. Version and provenance

The dataset version is `LUMAE_D1500_TEST378_AI_V1`. This package was created locally on **November 15, 2026** (Asia/Saigon). Sources A and B supplied the member bytes. The package places the split manifest from `dataset/` and release manifest from `release/` under `manifests/`. The parent dataset is `lumae_ads_d1500`, with records linked to AdsQA. Raw advertisements, CLIP features, checkpoints, model code, and evaluation logs are outside the annotation package.

The package is intended for handing off frozen annotations and metadata to the research team for use in the corresponding experiment environment. Licensing and redistribution rights for third-party videos and data remain unverified. Check the applicable source terms before sharing them outside the authorized scope.
