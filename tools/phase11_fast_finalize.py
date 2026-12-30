#!/usr/bin/env python3
"""Deterministic, no-render Phase 11 post-trial verification and packaging."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_SHA256 = "4a02c937ab0c601f2e7cd7c277679902a4a84b05778e7b690d5f2882883d89e3"
LIVE = ROOT / "data/runtime/current_feed.csv"
MODEL = ROOT / "data/models/isolation_forest_phase10_001.joblib"
REGISTRY = ROOT / "data/experiments/trial_registry_phase11.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def csv_records(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        require(fields is not None, f"Missing CSV header: {path.name}")
        rows = list(reader)
    require(all(None not in row and all(value is not None for value in row.values()) for row in rows),
            f"Malformed CSV row: {path.name}")
    return fields, rows


def verify_sha_ledger(trial: Path, ledger: Path) -> int:
    lines = ledger.read_text(encoding="ascii").splitlines()
    require(lines, "Empty trial SHA ledger")
    for line in lines:
        digest, sep, name = line.partition("  ")
        require(sep and len(digest) == 64 and name, "Malformed trial SHA ledger entry")
        target = trial / name
        require(target.is_file() and sha256(target) == digest.lower(), f"Trial checksum mismatch: {name}")
    return len(lines)


def verify_operator_markers(trial_id: str) -> list[dict]:
    folder = ROOT / "data/operator-markers" / trial_id
    if not folder.exists():
        return []
    result = []
    for path in sorted(folder.glob("*.json")):
        checksum = path.with_suffix(".sha256")
        require(checksum.is_file(), f"Missing operator marker checksum: {path.name}")
        expected = checksum.read_text(encoding="ascii").strip().split()[0].lower()
        actual = sha256(path)
        require(actual == expected, f"Operator marker checksum mismatch: {path.name}")
        record = read_json(path)
        require(record.get("trial_id") == trial_id and record.get("marker_id") == path.stem,
                f"Operator marker identity mismatch: {path.name}")
        result.append({"marker_id": path.stem, "kind": record.get("kind"),
                       "observed_at_utc": record.get("observed_at_utc"),
                       "ground_truth_status": record.get("ground_truth_status"),
                       "sha256": actual, "checksum_sha256": sha256(checksum)})
    return result


def service_state() -> dict:
    state = {}
    for unit in ("gas-acquisition.service", "gas-dashboard.service", "gas-telegram.service"):
        done = subprocess.run(["systemctl", "--user", "is-active", unit], text=True,
                              capture_output=True, check=False, timeout=5)
        state[unit] = done.stdout.strip() if done.returncode == 0 else "inactive"
    return state


def verify_live(status: dict, services: dict) -> dict:
    require(all(value == "active" for value in services.values()), "One or more monitoring services are not active")
    require(LIVE.is_symlink(), "current_feed is not a symbolic link")
    feed = LIVE.resolve(strict=True)
    require(feed.name == "live_sensor_readings.csv", "current_feed is not restored to LIVE sensor data")
    restored = status.get("restored", {})
    require(restored.get("source") == "SENSOR" and restored.get("model_status") == "READY" and
            restored.get("dashboard_health") == "ok" and restored.get("feed") == feed.name,
            "Controller did not verify restored SENSOR LIVE state")
    require(float(restored.get("age_s", 999)) <= 5.0, "Restored LIVE sample is stale")
    return {"services": services, "feed": str(feed), "sample_age_s": restored["age_s"],
            "model_status": restored["model_status"], "dashboard_health": restored["dashboard_health"],
            "sensor_owner": restored.get("sensor_owner")}


def update_registry(trial_id: str, manifest: dict, stats: dict, marker_records: list[dict],
                    trial_sha_count: int, registry_path: Path) -> str:
    require(registry_path.is_file(), "Phase 11 trial registry is missing")
    registry = read_json(registry_path)
    rows = registry.get("trials")
    require(isinstance(rows, list), "Phase 11 trial registry has no trials list")
    matches = [row for row in rows if row.get("trial_id") == trial_id]
    require(len(matches) == 1, "Trial must have exactly one registry reservation")
    entry = matches[0]
    require(entry.get("source") == "SENSOR" and entry.get("scenario_id") == manifest.get("scenario_id"),
            "Registry and trial source/scenario disagree")
    if entry.get("replaces_trial_id"):
        original = [row for row in rows if row.get("trial_id") == entry["replaces_trial_id"]]
        require(len(original) == 1 and original[0].get("protocol_deviation", {}).get("replacement_trial_id") == trial_id,
                "Replacement/original registry linkage is inconsistent")
    entry.update({
        "status": "COMPLETED_VERIFIED",
        "samples_sha256": manifest["dataset_sha256"],
        "manifest_sha256": sha256(ROOT / "data/experiments" / trial_id / "manifest.json"),
        "trial_integrity_sha256": sha256(ROOT / "data/experiments" / trial_id / "trial.integrity.json"),
        "trial_sha256_file_count": trial_sha_count,
        "model_sha256_after": sha256(MODEL),
        "operator_markers": marker_records,
        "finalization": {"finalized_utc": datetime.now(timezone.utc).isoformat(), **stats},
    })
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{registry_path.name}.", suffix=".tmp", dir=registry_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(registry, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, registry_path)
        dir_fd = os.open(registry_path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return sha256(registry_path)


def build_file_index(items: list[tuple[Path, str]]) -> dict[str, str]:
    result = {}
    for path, arcname in items:
        require(path.is_file() and not path.is_symlink(), f"Missing or unsafe artifact: {path}")
        result[arcname] = sha256(path)
    return result


def finalize(trial_id: str, evidence_stage: Path, archive_name: str | None = None) -> dict:
    started = time.perf_counter()
    trial_id = str(trial_id)
    require(trial_id and all(ch.isalnum() or ch in "_-" for ch in trial_id), "Invalid trial ID")
    trial = ROOT / "data/experiments" / trial_id
    evidence_stage = evidence_stage.resolve(strict=True)
    status_path = evidence_stage / "status.json"
    ledger = evidence_stage / "trial.sha256"
    require(trial.is_dir() and status_path.is_file() and ledger.is_file(), "Trial/evidence stage missing")
    status = read_json(status_path)
    manifest = read_json(trial / "manifest.json")
    require(status.get("state") == "COMPLETE" and manifest.get("trial_status") == "COMPLETED",
            "Trial is not complete")
    require(manifest.get("trial_id") == trial_id and manifest.get("source") == "SENSOR",
            "Trial identity/source mismatch")
    require(manifest.get("model_status") == "READY" and manifest.get("model_sha256") == EXPECTED_MODEL_SHA256,
            "Trial model is unavailable or has an unexpected hash")
    current_model_sha = sha256(MODEL)
    require(current_model_sha == EXPECTED_MODEL_SHA256 and status.get("model_sha256") == current_model_sha,
            "Production model SHA-256 mismatch")
    sample_fields, samples = csv_records(trial / "samples.csv")
    expected = int(manifest["sample_count"])
    require(expected > 0 and len(samples) == expected and len(samples) == int(status.get("sample_count", -1)),
            "Sample count differs between manifest, CSV and controller status")
    require(int(manifest.get("sampling_interval_seconds", 0)) == 1, "Sampling interval differs from approved protocol")
    for index, row in enumerate(samples):
        require(row.get("trial_id") == trial_id and row.get("source") == "SENSOR" and
                int(row.get("sample_index", -1)) == index, f"Sample identity/index mismatch at row {index}")
    valid = [row for row in samples if row.get("valid", "").lower() == "true"]
    valid_co = sum(row.get("co_valid", "").lower() == "true" for row in samples)
    valid_co2 = sum(row.get("co2_valid", "").lower() == "true" for row in samples)
    feature_ready = sum(row.get("feature_ready", "").lower() == "true" for row in samples)
    frame_counts = {key: sum(row.get("co_frame_state") == key for row in samples)
                    for key in ("FRESH", "REUSED", "EXPIRED", "NO_FRAME")}
    trial_sha_count = verify_sha_ledger(trial, ledger)
    timing_fields, timing = csv_records(trial / "cycle_timing.csv")
    require(len(timing) == expected and len(timing) == int(manifest.get("timing_record_count", -1)),
            "Cycle timing record count mismatch")
    required_timing = {"sample_index", "release_slot_index", "scheduled_deadline_monotonic_ns",
                       "actual_cycle_start_monotonic_ns", "actual_cycle_finish_monotonic_ns"}
    require(required_timing <= set(timing_fields), "Cycle timing schema mismatch")
    misses = 0
    skipped = 0
    previous_slot = None
    for index, row in enumerate(timing):
        require(int(row["sample_index"]) == index, f"Cycle timing sample index mismatch at {index}")
        slot = int(row["release_slot_index"])
        if previous_slot is not None:
            skipped += max(0, slot - previous_slot - 1)
        previous_slot = slot
        misses += int(int(row["actual_cycle_finish_monotonic_ns"]) > int(row["scheduled_deadline_monotonic_ns"]))
    stabilization_dir = evidence_stage / "stabilization"
    stabilization_manifest_path = stabilization_dir / "stabilization_manifest.json"
    stabilization_samples = stabilization_dir / "stabilization_samples.csv"
    require(stabilization_manifest_path.is_file() and stabilization_samples.is_file(), "Stabilization audit missing")
    stabilization = read_json(stabilization_manifest_path)
    require(stabilization.get("trial_id") == trial_id and stabilization.get("status") == "PASSED" and
            int(stabilization.get("stable_streak", 0)) >= 15 and
            sha256(stabilization_samples) == stabilization.get("samples_sha256"),
            "Post-handoff stabilization gate/audit failed")
    controller_sha_count = trial_sha_count
    services = service_state()
    live = verify_live(status, services)
    marker_records = verify_operator_markers(trial_id)
    require(marker_records, "Operator confirmation evidence is missing")
    stats = {
        "sample_count": expected, "valid_samples": len(valid), "invalid_samples": expected - len(valid),
        "co_valid_samples": valid_co, "co2_valid_samples": valid_co2,
        "feature_ready_samples": feature_ready, "co_frame_counts": frame_counts,
        "timing_records": len(timing), "deadline_misses": misses,
        "deadline_miss_ratio": misses / len(timing), "skipped_slots": skipped,
        "stabilization_observations": int(stabilization["observations"]),
        "stabilization_streak": int(stabilization["stable_streak"]),
        "model_sha256": current_model_sha,
    }
    registry_sha = update_registry(trial_id, manifest, stats, marker_records, trial_sha_count, REGISTRY)
    registry_after = json.loads(REGISTRY.read_text(encoding="utf-8"))
    registry_entry = next(row for row in registry_after["trials"] if row["trial_id"] == trial_id)
    require(registry_entry.get("status") == "COMPLETED_VERIFIED", "Atomic registry update did not persist")

    items: list[tuple[Path, str]] = []
    for path in sorted(trial.rglob("*")):
        if path.is_file():
            items.append((path, (PurePosixPath("trial") / path.relative_to(trial).as_posix()).as_posix()))
    for path in sorted(evidence_stage.iterdir()):
        if path.name in {"stabilization", "status.json", "trial.sha256", "progress.json", "scheduled_events.jsonl",
                         "collector.log", "telegram.log"} and path.is_file():
            items.append((path, (PurePosixPath("controller") / path.name).as_posix()))
    for path in sorted(stabilization_dir.rglob("*")):
        if path.is_file():
            items.append((path, (PurePosixPath("stabilization") / path.relative_to(stabilization_dir).as_posix()).as_posix()))
    marker_dir = ROOT / "data/operator-markers" / trial_id
    for path in sorted(marker_dir.rglob("*")):
        if path.is_file():
            items.append((path, (PurePosixPath("operator_markers") / path.relative_to(marker_dir).as_posix()).as_posix()))
    items.append((REGISTRY, "trial_registry_phase11.json"))
    file_hashes = build_file_index(items)
    archive_manifest = {
        "schema_version": "1.0", "trial_id": trial_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "SENSOR", "model_sha256": current_model_sha, "registry_sha256": registry_sha,
        "trial_sha_ledger_entries": trial_sha_count,
        "stabilization_manifest_sha256": sha256(stabilization_manifest_path),
        "stabilization_samples_sha256": sha256(stabilization_samples),
        "archived_file_count": len(file_hashes), "files_sha256": file_hashes,
    }
    manifest_tmp = evidence_stage / ".finalization_manifest.tmp"
    manifest_tmp.write_text(json.dumps(archive_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_tmp.replace(evidence_stage / "finalization_manifest.json")
    archive_manifest_path = evidence_stage / "finalization_manifest.json"
    archive_name = archive_name or f"phase11_fast_finalize_{trial_id}.tar.gz"
    archive = evidence_stage / archive_name
    require(not archive.exists(), "Fast-finalization archive already exists; refusing to overwrite")
    items.append((archive_manifest_path, "finalization_manifest.json"))
    archive_tmp = archive.with_suffix(archive.suffix + ".tmp")
    with tarfile.open(archive_tmp, "w:gz", compresslevel=3) as tar:
        for path, arcname in items:
            tar.add(path, arcname=arcname, recursive=False)
    os.replace(archive_tmp, archive)
    archive_sha = sha256(archive)
    (archive.with_suffix(archive.suffix + ".sha256")).write_text(f"{archive_sha}  {archive.name}\n", encoding="ascii")
    elapsed = time.perf_counter() - started
    return {
        "schema_version": "1.0", "trial_id": trial_id, "state": "FINALIZED",
        "archive_path": str(archive), "archive_sha256": archive_sha,
        "finalization_manifest_sha256": sha256(archive_manifest_path), "registry_sha256": registry_sha,
        "archived_file_count": len(file_hashes), "registry_status": registry_entry["status"],
        "model_sha256": current_model_sha, "live": live, "metrics": stats,
        "operator_markers": marker_records, "remote_processing_seconds": round(elapsed, 3),
    }


def verify_local(root: Path, expected_archive_sha: str) -> dict:
    root = root.resolve(strict=True)
    archive = root / "archive.tar.gz"
    require(sha256(archive) == expected_archive_sha.lower(), "Transferred archive SHA-256 mismatch")
    manifest = read_json(root / "finalization_manifest.json")
    checked = 0
    for name, expected in manifest["files_sha256"].items():
        rel = PurePosixPath(name)
        require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe archive path")
        path = root.joinpath(*rel.parts)
        require(path.is_file() and sha256(path) == expected, f"Extracted checksum mismatch: {name}")
        checked += 1
    return {"local_archive_sha256": expected_archive_sha, "verified_extracted_files": checked,
            "trial_id": manifest["trial_id"], "verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    remote = sub.add_parser("finalize")
    remote.add_argument("trial_id")
    remote.add_argument("--stage", type=Path, required=True)
    local = sub.add_parser("verify-local")
    local.add_argument("directory", type=Path)
    local.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    try:
        result = finalize(args.trial_id, args.stage) if args.command == "finalize" else verify_local(
            args.directory, args.archive_sha256)
    except (OSError, ValueError, KeyError, csv.Error, tarfile.TarError, subprocess.SubprocessError) as exc:
        parser.exit(2, json.dumps({"state": "FAILED", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
