"""Review physical SENSOR sessions and train an approved offline model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .anomaly_detector import IsolationForestDetector
from .config import DEFAULT_CONFIG, PipelineConfig
from .dataset_registry import verify_registry
from .experiment_logging import validate_trial_id
from .feature_extraction import build_session_features, model_matrix
from .models import SensorReading
from .preprocessing import CO_FRAME_POLICY_ID, model_input_exclusion
from .provenance import explicit_utc, git_metadata, has_sha256, manifest_path, read_json

_REQUIRED_FIELDS = {
    "session_id", "sample_id", "timestamp", "source", "co_ppm", "co2_ppm", "valid",
    "co_valid", "co2_valid", "co2_status", "co_is_fresh", "co_is_expired", "co_age_seconds", "co_frame_state",
}
_OFFICIAL_TRAINING = {f"baseline_sensor_{index:03d}" for index in range(1, 5)}
_OFFICIAL_VALIDATION = "baseline_sensor_005"
_CSV_BOOL = {"true": True, "false": False}


def _status(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _true(value: str) -> bool:
    return value.lower() == "true"


def _optional_float(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _baseline_observations(path: Path, config: PipelineConfig) -> tuple[list[SensorReading], dict]:
    record = read_json(manifest_path(path))
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (
        record.get("baseline_schema_version") != "1.0" or record.get("source") != "SENSOR"
        or record.get("purpose") != "TRAINING_BASELINE" or record.get("status") != "COMPLETED"
        or not isinstance(record.get("operator_notes"), str) or not record["operator_notes"].strip()
        or record.get("filename") != path.name or record.get("sha256") != digest
        or record.get("sampling_interval_seconds") != config.sampling_interval_seconds
        or type(record.get("sample_count")) is not int
    ):
        raise ValueError(f"{path}: expected a completed SENSOR baseline with matching SHA-256 and sampling configuration")
    identity = {}
    for key in ("session_id", "dataset_id"):
        value = record.get(key)
        if not isinstance(value, str):
            raise ValueError(f"{path}: missing {key} in acquisition manifest")
        validate_trial_id(value)
        identity[key] = value
    try:
        session_start = explicit_utc(record["start_timestamp_utc"])
        session_end = explicit_utc(record["end_timestamp_utc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid acquisition timeframe") from exc
    if session_end < session_start:
        raise ValueError(f"{path}: acquisition timeframe is reversed")

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not _REQUIRED_FIELDS.issubset(fields):
        raise ValueError(f"{path}: missing or duplicate baseline fields: {sorted(_REQUIRED_FIELDS.difference(fields))}")
    observations = []
    first = previous = None
    rows = 0
    for index, row in enumerate(reader):
        rows += 1
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path}:{reader.line_num}: invalid column count")
        if row["source"] != "SENSOR" or row["session_id"] != identity["session_id"]:
            raise ValueError(f"{path}:{reader.line_num}: source must be SENSOR and session_id must match provenance")
        if row["sample_id"] != str(index):
            raise ValueError(f"{path}:{reader.line_num}: missing, duplicate or out-of-order sample identity")
        try:
            stamp = explicit_utc(row["timestamp"])
        except ValueError as exc:
            raise ValueError(f"{path}:{reader.line_num}: timestamp must carry an explicit UTC offset") from exc
        if not session_start <= stamp <= session_end or (previous is not None and stamp <= previous):
            raise ValueError(f"{path}:{reader.line_num}: timestamp must increase within acquisition timeframe")
        if first is None:
            first = stamp
        previous = stamp
        observations.append(SensorReading(
            timestamp=stamp, monotonic_time=_optional_float(row.get("monotonic_time")) or 0.0,
            co_ppm=_optional_float(row["co_ppm"]), co2_ppm=_optional_float(row["co2_ppm"]),
            temperature_c=_optional_float(row.get("temperature_c")), humidity_rh=_optional_float(row.get("humidity_rh")),
            co2_status=_status(row["co2_status"]), source=row["source"], valid=_true(row["valid"]),
            error=row.get("error") or None, sample_id=row["sample_id"], co_valid=_true(row["co_valid"]),
            co_error=row.get("co_error") or None, co2_valid=_true(row["co2_valid"]), co2_error=row.get("co2_error") or None,
            co_frame_id=_status(row.get("co_frame_id", "")), co_age_seconds=_optional_float(row["co_age_seconds"]),
            co_is_fresh=_CSV_BOOL.get(row["co_is_fresh"].lower()),
            co_is_expired=_CSV_BOOL.get(row["co_is_expired"].lower()),
            co_frame_state=row["co_frame_state"],
        ))
    if rows != record["sample_count"] or first is None:
        raise ValueError(f"{path}: sample count is empty or differs from acquisition provenance")

    return observations, {
        **identity, "sha256": digest, "filename": path.name,
        "first_timestamp_utc": first.isoformat(), "last_timestamp_utc": previous.isoformat(),
        "sample_count": rows,
    }


def _baseline_features(observations: list[SensorReading], config: PipelineConfig) -> tuple[pd.DataFrame, dict]:
    samples = []
    invalid = Counter()
    statuses = Counter()
    for reading in observations:
        if reading.co2_status is not None:
            statuses[f"0x{reading.co2_status:04X}"] += 1
        reason = model_input_exclusion(reading, config)
        if reason is None:
            samples.append(reading)
        else:
            invalid[reason] += 1
    frame = build_session_features(samples, config)
    ready = len(model_matrix(frame))
    return frame, {
        "valid_sample_count": len(samples), "excluded_sample_count": sum(invalid.values()),
        "exclusion_counts": dict(invalid), "feature_ready_count": ready,
        "warmup_sample_count": len(samples) - ready, "stcc4_status_counts": dict(statuses),
    }


def _read_baseline(path: Path, config: PipelineConfig) -> tuple[pd.DataFrame, dict]:
    observations, identity = _baseline_observations(path, config)
    frame, audit = _baseline_features(observations, config)
    return frame, {**identity, **audit}


def _reserved_sessions(plan: dict, key: str) -> list[str]:
    sessions = plan.get(key, [])
    if not isinstance(sessions, list) or any(not isinstance(session, str) for session in sessions):
        raise ValueError(f"{key} must be a list of session IDs")
    for session in sessions:
        validate_trial_id(session)
    if len({session.casefold() for session in sessions}) != len(sessions):
        raise ValueError(f"Duplicate session ID in {key}")
    return sessions


def _read_plan(path: Path, config: PipelineConfig) -> tuple[pd.DataFrame, dict]:
    raw = path.read_bytes()
    plan = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(plan, dict) or plan.get("plan_schema_version") not in ("1.0", "1.1"):
        raise ValueError("Unsupported training plan schema")
    official = plan["plan_schema_version"] == "1.1"
    inputs = plan.get("training_datasets")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(value, str) and value for value in inputs):
        raise ValueError("Training plan requires a list of baseline CSV paths")
    validation = _reserved_sessions(plan, "validation_session_ids")
    pilot = _reserved_sessions(plan, "pilot_session_ids")
    testing = _reserved_sessions(plan, "testing_session_ids")
    if not official and not testing:
        raise ValueError("Training plan requires reserved testing session IDs")
    held_out = validation + pilot + testing
    held_out_ids = {session.casefold() for session in held_out}
    if len(held_out_ids) != len(held_out):
        raise ValueError("Validation, pilot and final testing session roles must be disjoint")
    if official and {session.casefold() for session in validation} != {_OFFICIAL_VALIDATION}:
        raise ValueError("The official independent normal validation session must be baseline_sensor_005")
    if _OFFICIAL_VALIDATION in {session.casefold() for session in pilot + testing}:
        raise ValueError("baseline_sensor_005 is reserved for independent normal validation")
    registry = None
    registered = {}
    if "dataset_registry" in plan:
        registry = verify_registry((path.parent / plan["dataset_registry"]).resolve())
        registered = {item["session_id"].casefold(): item for item in registry["datasets"] if "session_id" in item}
        for role, sessions in (("VALIDATION", validation), ("PILOT", pilot), ("TESTING", testing)):
            if any(registered.get(session.casefold(), {}).get("role") != role for session in sessions):
                raise ValueError(f"Training plan disagrees with dataset registry for {role}")
    test_inputs = plan.get("testing_datasets", [])
    if not isinstance(test_inputs, list):
        raise ValueError("testing_datasets must list registered test session IDs and SHA-256 values")
    hashes = set()
    registered_test_ids = set()
    for item in test_inputs:
        if not isinstance(item, dict) or not has_sha256(item.get("sha256")):
            raise ValueError("Testing dataset is missing its registered SHA-256")
        session = item.get("session_id")
        if not isinstance(session, str) or session.casefold() not in held_out_ids:
            raise ValueError("Held-out dataset session must be reserved in the plan")
        if session.casefold() in registered_test_ids or item["sha256"] in hashes:
            raise ValueError("Duplicate testing dataset identity or SHA-256")
        registered_test_ids.add(session.casefold())
        hashes.add(item["sha256"])

    seen = set()
    dataset_ids = set()
    datasets = []
    frames = []
    pending = []
    periods = []
    for source in inputs:
        baseline_path = (path.parent / source).resolve()
        if registry is not None:
            entry = registered.get(baseline_path.stem.casefold(), {})
            if entry.get("role") != "TRAINING":
                raise ValueError(f"Dataset registry excludes {source} from training")
            if entry["status"] == "PENDING":
                if source in pending:
                    raise ValueError(f"Duplicate pending training path: {source}")
                pending.append(source)
                continue
        frame, dataset = _read_baseline(baseline_path, config)
        session = dataset["session_id"].casefold()
        dataset_id = dataset["dataset_id"].casefold()
        if _OFFICIAL_VALIDATION in (session, dataset_id):
            raise ValueError("baseline_sensor_005 is reserved for independent normal validation")
        if session in held_out_ids or dataset_id in held_out_ids:
            raise ValueError(f"Training session or dataset {session!r} overlaps a reserved testing session, pilot, or validation session")
        if dataset["sha256"] in hashes:
            raise ValueError(f"Duplicate or overlapping training/testing dataset SHA-256: {source}")
        if session in seen or dataset_id in dataset_ids:
            raise ValueError(f"Duplicate training dataset or session identity: {source}")
        if registry is not None and (session != entry["session_id"].casefold() or dataset["sha256"] != entry["sha256"]):
            raise ValueError(f"Training dataset does not match registry: {source}")
        start = explicit_utc(dataset["first_timestamp_utc"])
        end = explicit_utc(dataset["last_timestamp_utc"])
        if any(start <= last and first <= end for first, last in periods):
            raise ValueError(f"Training dataset timestamp overlap: {source}")
        periods.append((start, end))
        seen.add(session)
        dataset_ids.add(dataset_id)
        hashes.add(dataset["sha256"])
        datasets.append(dataset)
        frames.append(frame)
    count = sum(dataset["feature_ready_count"] for dataset in datasets)
    if not official and (seen | dataset_ids) & _OFFICIAL_TRAINING:
        raise ValueError("Official baselines require the Phase 9.B training split (plan schema 1.1)")
    if official and not seen <= _OFFICIAL_TRAINING:
        raise ValueError("Only baseline_sensor_001 through baseline_sensor_004 belong to official training")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), {
        "training_plan_sha256": hashlib.sha256(raw).hexdigest(),
        **({"dataset_registry_sha256": registry["registry_sha256"], "pending_training_datasets": pending}
           if registry is not None else {}),
        "training_source": "SENSOR", "training_datasets": datasets,
        "preprocessing_policy_id": CO_FRAME_POLICY_ID,
        "validation_session_ids": validation, "pilot_session_ids": pilot,
        "testing_session_ids": testing, "testing_datasets": test_inputs, "training_sample_count": count,
        "ready_to_fit": not pending and count >= 2 and all(item["feature_ready_count"] > 0 for item in datasets)
        and (not official or (registry is not None and seen == _OFFICIAL_TRAINING and bool(pilot) and bool(testing))),
    }


def review_training_plan(path: Path, config: PipelineConfig = DEFAULT_CONFIG) -> dict:
    """Validate source, provenance and split without fitting a scaler or model."""
    return _read_plan(path, config)[1]


def train_from_plan(
    plan: Path, model_path: Path, *, model_id: str, approved: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> IsolationForestDetector:
    if not approved:
        raise PermissionError("Review the training plan before authorizing training")
    validate_trial_id(model_id)
    if model_path.exists() or manifest_path(model_path).exists():
        raise FileExistsError(f"Model destination already exists: {model_path}")
    frame, report = _read_plan(plan, config)
    if not report.pop("ready_to_fit"):
        raise ValueError("Training requires feature-ready rows in each training session and a complete approved split")
    revision, dirty = git_metadata()
    if revision is None or dirty is None:
        raise ValueError("Training requires an identifiable Git revision and working-tree status")
    provenance = {
        **report, "model_id": model_id, "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": revision, "git_dirty": dirty,
    }
    detector = IsolationForestDetector(config).fit(frame)
    detector.save(model_path, provenance)
    return IsolationForestDetector.load(model_path, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("review", help="Validate a training plan without fitting").add_argument("plan", type=Path)
    train = commands.add_parser("train", help="Fit a new artifact from a reviewed SENSOR plan")
    train.add_argument("plan", type=Path)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--model-id", required=True)
    train.add_argument("--approve", action="store_true", required=True)
    commands.add_parser("verify", help="Check a trusted local model without fitting").add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "review":
            result = review_training_plan(args.plan)
        elif args.action == "train":
            result = train_from_plan(args.plan, args.model, model_id=args.model_id, approved=args.approve).artifact_manifest
        else:
            result = IsolationForestDetector.load(args.model).artifact_manifest
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
