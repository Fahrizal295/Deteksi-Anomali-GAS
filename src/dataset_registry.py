"""Verify the official SENSOR split without writing to research artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from .acquisition_service import BASELINE_FIELDS
from .experiment_logging import EXPERIMENT_FIELDS, validate_trial_id, verify_trial_integrity
from .ground_truth import match_sample_intervals, read_csv_rows, read_trial_manifest
from .provenance import explicit_utc, has_sha256, manifest_path, read_json, sha256_file, verify_sha256

OFFICIAL_REGISTRY = "dataset-registry.phase9b.json"
BASELINE_ROLES = {f"baseline_sensor_{number:03d}": "TRAINING" if number < 5 else "VALIDATION"
                  for number in range(1, 6)}


def _verify_baseline(path: Path, entry: dict) -> tuple[dict, datetime, datetime]:
    manifest = manifest_path(path)
    verify_sha256(manifest, entry.get("manifest_sha256"))
    record = read_json(manifest)
    if ((record.get("baseline_schema_version"), record.get("dataset_id"), record.get("session_id"),
         record.get("source"), record.get("status"), record.get("filename"), record.get("sha256")) !=
            ("1.0", entry["session_id"], entry["session_id"], "SENSOR", "COMPLETED", path.name, entry["sha256"])):
        raise ValueError(f"{path.name}: baseline manifest identity or checksum mismatch")
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        raise ValueError(f"Missing baseline checksum sidecar: {sidecar.name}")
    checksums = {}
    for line in sidecar.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        filename = parts[1].lstrip("*") if len(parts) == 2 else path.name
        if filename in checksums or not has_sha256(parts[0]):
            raise ValueError(f"{sidecar.name}: duplicate or invalid checksum entry")
        checksums[filename] = parts[0]
    if checksums.get(path.name) != entry["sha256"] or (
        manifest.name in checksums and checksums[manifest.name] != entry["manifest_sha256"]
    ):
        raise ValueError(f"{path.name}: baseline checksum sidecar mismatch")
    start = explicit_utc(record["start_timestamp_utc"])
    end = explicit_utc(record["end_timestamp_utc"])
    previous = None
    count = 0
    for row in read_csv_rows(path, BASELINE_FIELDS):
        stamp = explicit_utc(row["timestamp"])
        if ((row["source"], row["session_id"], row["sample_id"]) != ("SENSOR", entry["session_id"], str(count))
                or not start <= stamp <= end or previous is not None and stamp <= previous):
            raise ValueError(f"{path.name}: invalid SENSOR sample identity or timestamp")
        count += 1
        previous = stamp
    if type(record.get("sample_count")) is not int or count != record["sample_count"] or count != 900:
        raise ValueError(f"{path.name}: expected 900 baseline samples matching the manifest")
    return {"sample_count": count, "column_count": len(BASELINE_FIELDS)}, start, end


def _verify_trial(path: Path, entry: dict) -> tuple[dict, datetime, datetime]:
    if path.name != "samples.csv":
        raise ValueError("Trial registry path must end in samples.csv")
    verify_sha256(path.parent / "manifest.json", entry.get("manifest_sha256"))
    manifest = read_trial_manifest(path.parent)
    if ((manifest.get("trial_status"), manifest["trial_id"], manifest.get("dataset_role")) !=
            ("COMPLETED", entry["session_id"], entry["role"])):
        raise ValueError(f"{path}: finalized trial identity or role mismatch")
    seal = verify_trial_integrity(path.parent, manifest)
    if not seal or seal["samples_sha256"] != entry["sha256"]:
        raise ValueError(f"{path}: registry requires a matching sealed trial")
    start = explicit_utc(manifest["start_timestamp_utc"])
    end = explicit_utc(manifest["end_timestamp_utc"])
    count = 0
    rows = read_csv_rows(path, EXPERIMENT_FIELDS)
    for row, _ in match_sample_intervals(rows, path.parent, manifest, verify_events=False):
        if not start <= explicit_utc(row["timestamp"]) <= end:
            raise ValueError(f"{path}: sample timestamp outside trial acquisition")
        count += 1
    if not count or type(manifest.get("sample_count")) is not int or count != manifest["sample_count"]:
        raise ValueError(f"{path}: sample count differs from finalized trial manifest")
    return {"sample_count": count, "column_count": len(EXPERIMENT_FIELDS)}, start, end


def verify_registry(path: Path) -> dict:
    digest = sha256_file(path)
    registry = read_json(path)
    if (registry.get("registry_schema_version"), registry.get("source")) != ("1.0", "SENSOR"):
        raise ValueError("Registry requires schema 1.0 and SENSOR source")
    entries = registry.get("datasets")
    if not isinstance(entries, list):
        raise ValueError("Registry requires a datasets list")
    ids, hashes, roles = set(), set(), set()
    periods, results = [], []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("source", "SENSOR") != "SENSOR":
            raise ValueError("Registry dataset requires SENSOR")
        role, state, identity = entry.get("role"), entry.get("status"), entry.get("session_id")
        if role not in ("TRAINING", "VALIDATION", "PILOT", "TESTING") or state not in ("VERIFIED", "PENDING"):
            raise ValueError("Unknown dataset role or status")
        roles.add(role)
        if identity is not None:
            if not isinstance(identity, str):
                raise ValueError("Dataset session ID must be a string")
            validate_trial_id(identity)
            key = identity.casefold()
            if key in ids:
                raise ValueError(f"Duplicate dataset session identity: {identity}")
            if BASELINE_ROLES.get(key) != role and (key in BASELINE_ROLES or role in ("TRAINING", "VALIDATION")):
                raise ValueError(f"{identity}: invalid official role {role}")
            ids.add(key)
        elif state == "VERIFIED" or role in ("TRAINING", "VALIDATION"):
            raise ValueError("Registry dataset session ID is missing")
        if state == "PENDING":
            if any(entry.get(key) is not None for key in ("sha256", "manifest_sha256")):
                raise ValueError("Pending dataset cannot claim a verified checksum")
            results.append(entry)
            continue
        dataset_hash = entry.get("sha256")
        if not has_sha256(dataset_hash) or dataset_hash in hashes:
            raise ValueError("Missing or duplicate dataset SHA-256 across registry roles")
        hashes.add(dataset_hash)
        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{identity}: missing dataset path")
        dataset = (path.parent / filename).resolve()
        if not dataset.is_relative_to(path.parent.resolve()):
            raise ValueError(f"{identity}: dataset path is outside the registry root")
        verify_sha256(dataset, dataset_hash)
        verifier = _verify_baseline if role in ("TRAINING", "VALIDATION") else _verify_trial
        details, start, end = verifier(dataset, entry)
        verify_sha256(dataset, dataset_hash)
        artifact_manifest = manifest_path(dataset) if role in ("TRAINING", "VALIDATION") else dataset.parent / "manifest.json"
        verify_sha256(artifact_manifest, entry.get("manifest_sha256"))
        if any(start <= previous_end and previous_start <= end for previous_start, previous_end in periods):
            raise ValueError(f"Dataset timestamp overlap: {identity}")
        periods.append((start, end))
        results.append({**entry, **details, "start_timestamp_utc": start.isoformat(),
                        "end_timestamp_utc": end.isoformat()})
    if not BASELINE_ROLES.keys() <= ids or roles != {"TRAINING", "VALIDATION", "PILOT", "TESTING"}:
        raise ValueError("Registry must declare all approved dataset roles and baseline identities")
    verify_sha256(path, digest)
    return {"registry_sha256": digest, "source": "SENSOR", "datasets": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", nargs="?", type=Path, default=Path(OFFICIAL_REGISTRY))
    args = parser.parse_args()
    try:
        print(json.dumps(verify_registry(args.registry), indent=2))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
