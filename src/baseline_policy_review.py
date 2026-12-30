"""Compare baseline policies and replay verified SENSOR rows without fitting."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import DEFAULT_CONFIG
from .feature_extraction import build_session_features
from .models import SensorReading
from .offline_training import _baseline_features, _baseline_observations
from .preprocessing import CO_FRAME_POLICY_ID
from .provenance import manifest_path, sha256_file
from .sensor_pipeline import SensorPipeline
from .validation import STCC4_ACCEPTED_STATUSES


def _old_candidate(reading: SensorReading) -> bool:
    return (
        reading.valid and reading.co_valid is True and reading.co2_valid is True
        and not reading.error and reading.co2_status in STCC4_ACCEPTED_STATUSES
        and reading.co_is_fresh is True and reading.co_is_expired is False
        and all(value is not None and math.isfinite(value) and value >= 0 for value in (reading.co_ppm, reading.co2_ppm))
    )


def _stats(values: pd.Series) -> dict:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    finite = finite[finite.map(math.isfinite)]
    if finite.empty:
        return {"count": 0, **dict.fromkeys(("min", "max", "mean", "median", "std"))}
    return {
        "count": len(finite), "min": float(finite.min()), "max": float(finite.max()),
        "mean": float(finite.mean()), "median": float(finite.median()),
        "std": float(finite.std()) if len(finite) > 1 else None,
    }


def _intervals(frame: pd.DataFrame) -> dict:
    values = frame["timestamp"].diff().dt.total_seconds().dropna() if not frame.empty else pd.Series(dtype=float)
    return {
        **_stats(values),
        "distribution_seconds": {
            "less_than_0_95": int(values.lt(0.95).sum()),
            "0_95_through_1_05": int(values.between(0.95, 1.05).sum()),
            "over_1_05_through_1_5": int((values.gt(1.05) & values.le(1.5)).sum()),
            "over_1_5": int(values.gt(1.5).sum()),
        },
    }


def review_session(path: Path) -> dict:
    sidecar = manifest_path(path)
    before = {"csv": sha256_file(path), "manifest": sha256_file(sidecar)}
    observations, identity = _baseline_observations(path, DEFAULT_CONFIG)
    actual, audit = _baseline_features(observations, DEFAULT_CONFIG)
    original = build_session_features([row for row in observations if _old_candidate(row)])

    # Replay one actual session at a time. No detector is created or fitted.
    pipeline = SensorPipeline(None)
    rows = [pipeline.process(reading) for reading in observations]
    columns = ["timestamp", "co_ma", "co2_ma", "feature_ready"]
    admitted_timestamps = {reading.timestamp for reading in pipeline.valid_samples}
    replay = pd.DataFrame([row for row in rows if row["timestamp"] in admitted_timestamps], columns=columns)
    if not actual.empty:
        pd.testing.assert_frame_equal(actual[columns], replay, check_dtype=False, check_exact=True)
    elif not replay.empty:
        raise ValueError("Runtime admitted rows that training rejected")
    if any(row["feature_ready"] for row in rows if row["timestamp"] not in admitted_timestamps):
        raise ValueError("Runtime marked an excluded observation feature-ready")
    if any(row["anomaly_score"] is not None or row["is_anomaly"] is not None for row in rows):
        raise ValueError("Replay without a model produced an Isolation Forest output")

    after = {"csv": sha256_file(path), "manifest": sha256_file(sidecar)}
    if before != after or before["csv"] != identity["sha256"]:
        raise ValueError(f"{path}: dataset or manifest changed during review")
    states = Counter(reading.co_frame_state or "UNKNOWN" for reading in observations)
    original_ready = int(original["feature_ready"].sum())
    ready = audit["feature_ready_count"]
    return {
        **identity,
        "policy_id": CO_FRAME_POLICY_ID,
        "co_max_frame_age_seconds": DEFAULT_CONFIG.ze07_freshness_timeout_seconds,
        "raw_valid_samples": sum(reading.valid for reading in observations),
        "raw_invalid_samples": sum(not reading.valid for reading in observations),
        "frame_states": {**dict.fromkeys(("FRESH", "REUSED", "EXPIRED"), 0), **states},
        "excluded_samples": audit["exclusion_counts"],
        "previous_candidates_before_warmup": len(original),
        "previous_candidates_after_warmup": original_ready,
        "candidates_before_warmup": len(actual),
        "candidates_after_warmup": ready,
        "candidate_change_before_warmup": len(actual) - len(original),
        "candidate_change_after_warmup": ready - original_ready,
        "reused_candidate_cycles": sum(reading.co_frame_state == "REUSED" for reading in pipeline.valid_samples),
        "distinct_co_frame_ids": len({reading.co_frame_id for reading in pipeline.valid_samples if reading.co_frame_id is not None}),
        "raw_gas_statistics": {
            field: _stats(pd.Series([getattr(reading, field) for reading in observations], dtype=float))
            for field in ("co_ppm", "co2_ppm")
        },
        "candidate_gas_statistics": {field: _stats(actual[field]) for field in ("co_ppm", "co2_ppm")},
        "moving_average_statistics": {field: _stats(actual[field]) for field in ("co_ma", "co2_ma")},
        "candidate_interval_statistics": _intervals(actual),
        "feature_ready_interval_statistics": _intervals(actual.loc[actual["feature_ready"]]),
        "training_inference_parity": True,
        "sha256_before": before,
        "sha256_after": after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baselines", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        sessions = [review_session(path) for path in args.baselines]
        if len({session["session_id"].casefold() for session in sessions}) != len(sessions):
            raise ValueError("Expected distinct baseline sessions")
    except (AssertionError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"sessions": sessions}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
