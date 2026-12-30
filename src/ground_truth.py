"""Label experiment samples using independent protocol intervals."""

from __future__ import annotations

import argparse
import csv
import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .experiment_logging import EXPERIMENT_FIELDS, EXPERIMENT_SCHEMA_VERSION, SCENARIO_IDS, validate_trial_id
from .cycle_timing import TIMING_FILE
from .scenario_correction import read_scenario_assignment
from .experiment_logging import LEGACY_EXPERIMENT_SCHEMA_VERSION, SEALED_EXPERIMENT_SCHEMAS, TRIAL_INTEGRITY, verify_trial_integrity
from .provenance import explicit_utc, read_json, sha256_file, utc_now, verify_sha256, write_new_json

EVENT_FIELDS = (
    "trial_id", "event_id", "event_start_utc", "event_end_utc", "start_sample_index",
    "end_sample_index", "affected_gas", "label_source", "reference_crossing_utc", "notes",
)
LABEL_FIELDS = ("ground_truth", "label_source", "event_id", "evaluation_eligible", "exclusion_reason")
SENSOR_LABELS = {
    "MANUAL_NORMAL": 0, "MANUAL_EVENT": 1, "MANUAL_AMBIGUOUS": None,
    "REFERENCE_NORMAL": 0, "REFERENCE_EVENT": 1, "REFERENCE_AMBIGUOUS": None,
}


@dataclass(frozen=True)
class Interval:
    event_id: str
    start: datetime
    end: datetime
    label: int | None
    source: str
    affected_gas: str
    reference_crossing: datetime | None = None


def label_paths(trial_dir: Path, revision: int = 1) -> tuple[Path, Path, Path]:
    if type(revision) is not int or revision < 1:
        raise ValueError("Ground truth revision must be a positive integer")
    suffix = "" if revision == 1 else f".rev{revision:03}"
    events = trial_dir / f"trial_events{suffix}.csv"
    labeled = trial_dir / f"labeled_samples{suffix}.csv"
    return events, labeled, labeled.with_suffix(".csv.provenance.json")


def create_trial_events(trial_dir: Path, revision: int = 1) -> Path:
    """Create a blank template for independent sensor reference records."""
    path, _, _ = label_paths(trial_dir, revision)
    with path.open("x", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, EVENT_FIELDS).writeheader()
    return path


def read_trial_manifest(trial_dir: Path) -> dict:
    with (trial_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("experiment_schema_version") not in (
        *SEALED_EXPERIMENT_SCHEMAS, LEGACY_EXPERIMENT_SCHEMA_VERSION,
    ):
        raise ValueError("Unsupported experiment manifest schema")
    if manifest.get("source") != "SENSOR":
        raise ValueError("Research trial manifests require source SENSOR")
    if manifest.get("scenario_id") not in SCENARIO_IDS:
        raise ValueError("Invalid scenario_id in manifest")
    trial_id = manifest.get("trial_id")
    if not isinstance(trial_id, str):
        raise ValueError("Missing trial_id in manifest")
    validate_trial_id(trial_id)
    assignment = read_scenario_assignment(trial_dir, manifest)
    if assignment is not None:
        manifest["scenario_assignment"] = assignment
    return manifest


def read_csv_rows(path: Path, fields: tuple[str, ...]):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Unexpected header in {path.name}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{reader.line_num}: invalid column count")
            yield row


def _index(value: str, field: str) -> int:
    if not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def parse_utc(value: str, field: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if dt.utcoffset() is None:
            raise ValueError("missing offset")
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be an ISO 8601 timestamp with an explicit offset") from exc


def read_trial_intervals(trial_dir: Path, manifest: dict, revision: int = 1) -> list[Interval]:
    intervals = []
    event_ids = set()
    events_path, _, _ = label_paths(trial_dir, revision)
    for row in read_csv_rows(events_path, EVENT_FIELDS):
        if row["trial_id"] != manifest["trial_id"]:
            raise ValueError("Event trial_id does not match manifest")
        event_id = row["event_id"].strip()
        if not event_id or event_id in event_ids:
            raise ValueError(f"Empty or duplicate event_id: {event_id!r}")
        event_ids.add(event_id)
        source = row["label_source"]
        if source not in SENSOR_LABELS:
            raise ValueError(f"Unsupported independent label_source for {manifest['source']}: {source!r}")
        label = SENSOR_LABELS[source]
        gas = row["affected_gas"]
        crossing = None
        if gas not in ("CO", "CO2", "BOTH", "NONE") or (label == 1 and gas == "NONE"):
            raise ValueError(f"Invalid affected_gas for event {event_id}")
        if row["start_sample_index"] or row["end_sample_index"]:
            raise ValueError("SENSOR event coordinates must use measurement timestamps")
        if not row["notes"].strip():
            raise ValueError("SENSOR intervals require notes documenting independent evidence and clock synchronization")
        start = parse_utc(row["event_start_utc"], "event_start_utc")
        end = parse_utc(row["event_end_utc"], "event_end_utc")
        if row["reference_crossing_utc"]:
            crossing = parse_utc(row["reference_crossing_utc"], "reference_crossing_utc")
            if label != 1 or not start <= crossing < end:
                raise ValueError("reference_crossing_utc must be within an anomaly event")
        if end <= start:
            raise ValueError(f"Event {event_id} has an empty or reversed interval")
        intervals.append(Interval(event_id, start, end, label, source, gas, crossing))

    intervals.sort(key=lambda event: event.start)
    for previous, current in zip(intervals, intervals[1:]):
        if current.start < previous.end:
            raise ValueError(f"Overlapping events: {previous.event_id} and {current.event_id}")
    return intervals


def parse_boolean(value: str, field: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise ValueError(f"{field} must be True or False")
    return value.lower() == "true"


def if_exclusion_reasons(
    row: dict[str, str], manifest: dict, label: int | None, *, check_prediction: bool = False,
) -> list[str]:
    reasons = []
    if not parse_boolean(row["valid"], "valid"):
        reasons.append("INVALID_SAMPLE")
    elif not parse_boolean(row["feature_ready"], "feature_ready"):
        reasons.append("WARM_UP")
    if label is None:
        reasons.append("AMBIGUOUS_OR_UNLABELED")
    statuses = (row["model_status"], manifest.get("model_status"))
    if statuses != ("READY", "READY") or not (
        manifest.get("model_type", "IsolationForest") == "IsolationForest"
        and isinstance(manifest.get("isolation_forest_config"), dict)
        and manifest.get("isolation_forest_config") and manifest.get("model_feature_names")
        and isinstance(manifest.get("model_feature_names"), list)
    ):
        reasons.append("MODEL_UNAVAILABLE")
    elif (check_prediction or not reasons) and row["if_prediction"] not in ("-1", "+1", "1"):
        reasons.append("INVALID_IF_PREDICTION")
    return reasons


def match_sample_intervals(
    rows, trial_dir: Path, manifest: dict, *, verify_events: bool = True,
    intervals: list[Interval] | None = None,
    revision: int = 1,
):
    """Validate trial coordinates and match the independently recorded intervals."""
    if intervals is None:
        intervals = read_trial_intervals(trial_dir, manifest, revision) if verify_events else []
    starts = [event.start for event in intervals]
    training_periods = []
    if manifest.get("training_datasets") is not None:
        try:
            for entry in manifest["training_datasets"]:
                if entry["session_id"].casefold() == manifest["trial_id"].casefold():
                    raise ValueError("Trial ID overlaps a training session")
                training_periods.append((explicit_utc(entry["first_timestamp_utc"]),
                                         explicit_utc(entry["last_timestamp_utc"])))
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Invalid trial model training provenance") from exc
    previous_timestamp = None
    for index, row in enumerate(rows):
        if any(row[key] != manifest[key] for key in ("trial_id", "scenario_id", "source")):
            raise ValueError("Sample identity or source does not match manifest")
        if _index(row["sample_index"], "sample_index") != index:
            raise ValueError("sample_index values must be contiguous and start at zero")
        timestamp = parse_utc(row["timestamp"], "measurement timestamp")
        if any(start <= timestamp <= end for start, end in training_periods):
            raise ValueError("Trial measurements overlap a model training session")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("Sample measurement timestamps must be strictly increasing")
        previous_timestamp = timestamp
        position = bisect_right(starts, timestamp) - 1
        event = intervals[position] if position >= 0 and timestamp < intervals[position].end else None
        yield row, event


def _label_files(folder: Path, revision: int) -> dict[str, Path]:
    events, output, _ = label_paths(folder, revision)
    return {
        "manifest_sha256": folder / "manifest.json",
        "samples_sha256": folder / "samples.csv",
        "trial_events_sha256": events,
        "labeled_samples_sha256": output,
    }


def verify_label_provenance(folder: Path, manifest: dict, revision: int = 1) -> dict:
    label_paths(folder, revision)
    if manifest.get("trial_status") != "COMPLETED":
        raise ValueError("Ground truth requires a completed trial")
    seal = verify_trial_integrity(folder, manifest)
    current = None
    while revision > 0:
        events, _, sidecar = label_paths(folder, revision)
        if not sidecar.is_file():
            raise ValueError(f"Missing ground truth checksum provenance: {sidecar.name}")
        record = read_json(sidecar)
        if (record.get("schema_version"), record.get("trial_id"), record.get("source"), record.get("revision")) != (
            "1.0", manifest["trial_id"], "SENSOR", revision,
        ):
            raise ValueError("Ground truth checksum provenance identity mismatch")
        if seal is not None:
            verify_sha256(folder / TRIAL_INTEGRITY, record.get("trial_integrity_sha256"))
        for key, path in _label_files(folder, revision).items():
            verify_sha256(path, record.get(key))
        if record.get("ledger_filename") != events.name:
            raise ValueError("Ground truth ledger filename mismatch")
        if not isinstance(record.get("created_utc"), str):
            raise ValueError("Missing ground truth provenance timestamp")
        explicit_utc(record["created_utc"])
        if current is None:
            current = record
        if revision > 1:
            if not isinstance(record.get("revision_note"), str) or not record["revision_note"].strip():
                raise ValueError("Ground truth revision requires a reason")
            verify_sha256(label_paths(folder, revision - 1)[2], record.get("previous_revision_sha256"))
        revision -= 1
    return current


def evaluation_input(folder: Path, manifest: dict, revision: int = 1) -> dict:
    _, _, sidecar = label_paths(folder, revision)
    schema = manifest["experiment_schema_version"]
    modern = schema in SEALED_EXPERIMENT_SCHEMAS
    complete = manifest.get("trial_status") == "COMPLETED"
    if complete and (modern or sidecar.is_file()):
        verify_label_provenance(folder, manifest, revision)
    elif modern and (folder / TRIAL_INTEGRITY).is_file():
        verify_trial_integrity(folder, manifest)
    elif not modern:
        verify_trial_integrity(folder, manifest)
    paths = {**_label_files(folder, revision), "label_provenance_sha256": sidecar,
             "trial_integrity_sha256": folder / TRIAL_INTEGRITY}
    if schema == EXPERIMENT_SCHEMA_VERSION:
        paths["timing_ledger_sha256"] = folder / TIMING_FILE
    return {
        **{key: sha256_file(path) if path.is_file() else None for key, path in paths.items()},
        "trial_id": manifest["trial_id"], "trial_status": manifest.get("trial_status"),
        "model_sha256": manifest.get("model_sha256"), "preprocessing_policy_id": manifest.get("preprocessing_policy_id"),
        "provenance_status": "INCOMPLETE" if not complete else ("VERIFIED" if modern else "LEGACY_UNVERIFIED"),
        **({"scenario_correction_sha256": manifest["scenario_assignment"]["correction_sha256"]}
           if "scenario_assignment" in manifest else {}),
    }


def label_trial(trial_dir: Path, revision: int = 1, revision_note: str | None = None) -> Path:
    manifest = read_trial_manifest(trial_dir)
    if manifest.get("trial_status") != "COMPLETED":
        raise ValueError("Finish the trial before labeling its samples")
    seal = verify_trial_integrity(trial_dir, manifest)
    events, output, sidecar = label_paths(trial_dir, revision)
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"Ground truth revision already exists: {revision}")
    previous_hash = None
    if revision > 1:
        if not revision_note or not revision_note.strip():
            raise ValueError("Ground truth revision requires a reason")
        verify_label_provenance(trial_dir, manifest, revision - 1)
        previous_hash = sha256_file(label_paths(trial_dir, revision - 1)[2])
    inputs = {key: sha256_file(path) for key, path in _label_files(trial_dir, revision).items()
              if key != "labeled_samples_sha256"}
    if seal is not None:
        verify_sha256(trial_dir / "manifest.json", seal["manifest_sha256"])
        verify_sha256(trial_dir / "samples.csv", seal["samples_sha256"])
    seal_hash = sha256_file(trial_dir / TRIAL_INTEGRITY) if seal is not None else None
    output_rows = []
    rows = read_csv_rows(trial_dir / "samples.csv", EXPERIMENT_FIELDS)
    for row, event in match_sample_intervals(rows, trial_dir, manifest, revision=revision):
        label = event.label if event is not None else None
        reasons = if_exclusion_reasons(row, manifest, label)
        output_rows.append({
            **row,
            "ground_truth": label,
            "label_source": event.source if event is not None else None,
            "event_id": event.event_id if event is not None else None,
            "evaluation_eligible": not reasons,
            "exclusion_reason": ";".join(reasons),
        })
    if manifest.get("sample_count", len(output_rows)) != len(output_rows):
        raise ValueError("Sample row count does not match the finalized manifest")

    for key, expected in inputs.items():
        verify_sha256(_label_files(trial_dir, revision)[key], expected)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, EXPERIMENT_FIELDS + LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    write_new_json(sidecar, {
        "schema_version": "1.0", "trial_id": manifest["trial_id"], "source": "SENSOR",
        "revision": revision, "revision_note": revision_note, "created_utc": utc_now(),
        "ledger_filename": events.name, "previous_revision_sha256": previous_hash,
        "trial_integrity_sha256": seal_hash, **inputs, "labeled_samples_sha256": sha256_file(output),
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("label", "init-events"))
    parser.add_argument("trial_dir", type=Path)
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--revision-note")
    args = parser.parse_args()
    try:
        if args.action == "init-events":
            read_trial_manifest(args.trial_dir)
            path = create_trial_events(args.trial_dir, args.revision)
        else:
            path = label_trial(args.trial_dir, args.revision, args.revision_note)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(path)


if __name__ == "__main__":
    main()
