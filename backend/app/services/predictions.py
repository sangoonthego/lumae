"""Prediction adaptation and LUMAE heuristic interpretation (schema 1.0)."""

from __future__ import annotations

import logging
import math
from typing import Any

from backend.app.errors import ApiFailure
from backend.app.manifest import MODEL

LOG = logging.getLogger("lumae.predictions")

HOOK_EARLY_RATIO = 0.35
HOOK_MIN_CONFIDENCE = 0.50
HOOK_MIN_EARLY_OVERLAP = 0.50
SAMPLE_TOLERANCE_SECONDS = 2.0
ZERO_WIDTH_EPSILON = 1e-6


def finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ApiFailure("MALFORMED_RESPONSE", "Model returned non-finite or invalid values.")
    return float(value)


def adapt_predictions(
    raw: object,
    queries: list[dict[str, Any]],
    duration: float,
    *,
    temporal_resolution_seconds: int | None = None,
) -> list[dict[str, Any]]:
    """Convert raw predictor output to schema 1.0, filtering zero-width proposals and sorting by confidence.

    - Non-finite values, wrong shapes, out-of-range coordinates, or inverted intervals (start > end + eps)
      raise MALFORMED_RESPONSE (HTTP 502).
    - Degenerate zero-width proposals (|end - start| <= eps, which DETR boundary clamping can emit) are
      dropped instead of failing the entire request.
    - Valid windows are deterministically sorted by (-confidence, start, end).
    - Raw saliency scores (including negative values) are preserved verbatim.
    """
    if not isinstance(raw, list) or len(raw) != len(queries):
        raise ApiFailure("MALFORMED_RESPONSE", "Model returned an unexpected query count.")
    clip_duration = (
        temporal_resolution_seconds
        if temporal_resolution_seconds is not None
        else MODEL["temporal_resolution_seconds"]
    )
    max_end = duration + SAMPLE_TOLERANCE_SECONDS
    result = []
    for item, query in zip(raw, queries):
        if not isinstance(item, dict) or item.get("query") != query["query"]:
            raise ApiFailure("MALFORMED_RESPONSE", "Model query output did not match the request.")
        windows_raw = item.get("pred_relevant_windows")
        saliency_raw = item.get("pred_saliency_scores")
        if not isinstance(windows_raw, list) or not isinstance(saliency_raw, list):
            raise ApiFailure("MALFORMED_RESPONSE", "Model omitted temporal output or saliency.")
        windows = []
        for row in windows_raw:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an invalid temporal window.")
            start, end, confidence = (finite_number(x) for x in row)
            if not (0.0 <= confidence <= 1.0):
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an out-of-range confidence score.")
            if start < -ZERO_WIDTH_EPSILON or end > max_end or start > end + ZERO_WIDTH_EPSILON:
                raise ApiFailure("MALFORMED_RESPONSE", "Model returned an out-of-range temporal window.")
            start = max(0.0, start)
            if end - start <= ZERO_WIDTH_EPSILON:
                LOG.debug("Dropping degenerate zero-width proposal [%.4f, %.4f] for query %s", start, end, query["id"])
                continue
            windows.append({"start": start, "end": end, "confidence": confidence})
        windows.sort(key=lambda w: (-w["confidence"], w["start"], w["end"]))
        saliency = [finite_number(x) for x in saliency_raw]
        result.append(
            {
                "query_id": query["id"],
                "intent": query["intent"],
                "query": query["query"],
                "windows": windows,
                "raw_saliency_scores": saliency,
                "saliency_clip_duration_seconds": clip_duration,
            }
        )
    return result


def interpretation(predictions: list[dict[str, Any]], duration: float) -> dict[str, Any]:
    hook = None
    demo = None
    benefit = None
    for prediction in predictions:
        windows = prediction["windows"]
        intent = prediction["intent"]
        if intent == "hook_candidate" and hook is None:
            for window in windows:
                overlap = max(0.0, min(window["end"], duration * HOOK_EARLY_RATIO) - window["start"])
                span = window["end"] - window["start"]
                if (
                    window["confidence"] >= HOOK_MIN_CONFIDENCE
                    and span > 0
                    and (overlap / span) >= HOOK_MIN_EARLY_OVERLAP
                ):
                    hook = window.copy()
                    break
        if intent == "demo_moment" and demo is None and windows:
            demo = {"provenance": "MODEL_OUTPUT", **windows[0]}
        if intent == "benefit_moment" and benefit is None and windows:
            benefit = {"provenance": "MODEL_OUTPUT", **windows[0]}
    core = None
    if demo and benefit:
        start, end = max(demo["start"], benefit["start"]), min(demo["end"], benefit["end"])
        if start < end:
            core = {"provenance": "DERIVED", "start": start, "end": end}
    return {
        "hook": {
            "provenance": "HEURISTIC",
            "status": "detected" if hook else "not_confidently_detected",
            "candidate": hook,
        },
        "demo_moment": demo,
        "result_moment": benefit,
        "core_action_region": core,
    }
