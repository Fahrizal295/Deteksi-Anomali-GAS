"""Standalone acquisition process for Raspberry Pi sensors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import time
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from .acquisition_control import AcquisitionLock, read_command
from .anomaly_detector import IsolationForestDetector
from .config import DEFAULT_CONFIG
from .cycle_timing import CycleTiming, NS_PER_SECOND
from .experiment_logging import DEFAULT_EXPERIMENTS_DIR, SCENARIO_IDS, TRIAL_ROLES, open_experiment, validate_trial_id
from .ground_truth import create_trial_events
from .models import LIVE_FIELDS, SensorReading
from .provenance import git_metadata, manifest_path, sha256_file, write_new_json
from .sensor_pipeline import SensorPipeline
from .trial_stability import stabilize
from .validation import validate_reading

BASELINE_FIELDS = (
    "session_id",
    "sample_id",
    "timestamp",
    "co_ppm",
    "co2_ppm",
    "temperature_c",
    "humidity_rh",
    "co2_status",
    "valid",
    "error",
    "source",
    "monotonic_time",
    "co_valid",
    "co_error",
    "co2_valid",
    "co2_error",
    "co_timestamp",
    "co2_timestamp",
    "cycle_start_timestamp",
    "cycle_end_timestamp",
    "cycle_start_monotonic",
    "cycle_end_monotonic",
    "co_diagnostics",
    "co2_diagnostics",
    "co_frame_id",
    "co_age_seconds",
    "co_is_fresh",
    "co_is_expired",
    "co_frame_state",
)

DEFAULT_LIVE_OUTPUT = Path("data/live_sensor_readings.csv")


def _write_row(path: Path, row: dict[str, object]) -> None:
    """Append a live row only when the existing header is exactly compatible."""
    if row.get("source") != "SENSOR":
        raise ValueError("The live feed requires source SENSOR")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = LIVE_FIELDS
    exists = path.exists() and path.stat().st_size > 0
    needs_separator = False
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = tuple(next(reader, ()))
            first = next(reader, None)
        if header != fields:
            raise ValueError(
                f"Existing live CSV has incompatible header {header!r}; "
                f"expected {fields!r}. Choose a new output path; old data was not changed."
            )
        if first is not None and (len(first) != len(fields) or first[fields.index("source")] != "SENSOR"):
            raise ValueError("Existing live feed requires source SENSOR. Choose a new output path.")
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_separator = handle.read(1) != b"\n"
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        elif needs_separator:
            handle.write("\n")
        writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def _sensor_reading(co_reader, co2_reader) -> SensorReading:
    cycle_start_monotonic = time.monotonic()
    cycle_start_timestamp = datetime.now(timezone.utc)
    co = co2 = None
    co_error = co2_error = None
    co_snapshot = None
    if hasattr(co_reader, "snapshot"):
        try:
            co_snapshot = co_reader.snapshot()
            co = co_snapshot.reading
            if co_snapshot.is_expired:
                co_error = "ZE07-CO: frame expired"
            elif co is None:
                co_error = f"ZE07-CO: {co_snapshot.error or 'no frame available'}"
            elif not co.valid:
                co_error = f"ZE07-CO: {co.error or 'invalid frame'}"
            # snapshot.error is the background thread's last communication
            # error. It remains in co_diagnostics, but must not invalidate a
            # current valid frame that was received before that error.
        except Exception as exc:
            co_error = f"ZE07-CO snapshot: {exc}"
    else:
        try:
            co = co_reader.read()
        except Exception as exc:
            co_error = f"ZE07-CO: {exc}"
    try:
        co2 = co2_reader.read()
    except Exception as exc:
        co2_error = f"STCC4: {exc}"

    cycle_end_monotonic = time.monotonic()
    cycle_end_timestamp = datetime.now(timezone.utc)
    errors = [error for error in (co_error, co2_error, getattr(co, "error", None), getattr(co2, "error", None)) if error]
    co_diagnostics = json.dumps(getattr(co_reader, "diagnostics", {}), sort_keys=True)
    co2_diagnostics = json.dumps(getattr(co2_reader, "diagnostics", {}), sort_keys=True)
    return SensorReading(
        # Combined rows use one consistent cycle-end UTC timestamp. Individual
        # sensor timestamps remain available for communication diagnostics.
        timestamp=cycle_end_timestamp,
        monotonic_time=cycle_end_monotonic,
        co_ppm=co.co_ppm if co is not None else None,
        co2_ppm=co2.co2_ppm if co2 is not None else None,
        temperature_c=co2.temperature_c if co2 is not None else None,
        humidity_rh=co2.humidity_rh if co2 is not None else None,
        co2_status=co2.co2_status if co2 is not None else None,
        source="SENSOR",
        valid=bool(
            co is not None
            and co2 is not None
            and co.valid
            and co2.valid
            and not (co_snapshot is not None and co_snapshot.is_expired)
        ),
        error="; ".join(errors) or None,
        co_valid=(co.valid and not co_snapshot.is_expired) if co is not None and co_snapshot is not None else (co.valid if co is not None else False),
        co_error=co_error or (co.error if co is not None else None),
        co2_valid=co2.valid if co2 is not None else False,
        co2_error=co2_error or (co2.error if co2 is not None else None),
        co_timestamp=co.timestamp if co is not None else None,
        co2_timestamp=co2.timestamp if co2 is not None else None,
        cycle_start_timestamp=cycle_start_timestamp,
        cycle_end_timestamp=cycle_end_timestamp,
        cycle_start_monotonic=cycle_start_monotonic,
        cycle_end_monotonic=cycle_end_monotonic,
        co_diagnostics=co_diagnostics,
        co2_diagnostics=co2_diagnostics,
        co_frame_id=co_snapshot.frame_id if co_snapshot is not None else None,
        co_age_seconds=co_snapshot.age_seconds if co_snapshot is not None else None,
        co_is_fresh=co_snapshot.is_fresh if co_snapshot is not None else (co is not None),
        co_is_expired=co_snapshot.is_expired if co_snapshot is not None else False,
        co_frame_state=co_snapshot.frame_state if co_snapshot is not None else ("DIRECT" if co is not None else "NO_FRAME"),
    )


def _sensor_readers():
    from .sensors.stcc4 import STCC4Reader
    from .sensors.ze07_co import ZE07COBackgroundReader

    return ZE07COBackgroundReader(
        freshness_timeout_seconds=DEFAULT_CONFIG.ze07_freshness_timeout_seconds
    ), STCC4Reader()


def _close_sensor_readers(co_reader, co2_reader) -> None:
    try:
        if hasattr(co_reader, "stop"):
            co_reader.stop()
        else:
            co_reader.close()
    finally:
        co2_reader.close()


BASELINE_PURPOSES = ("TRAINING_BASELINE", "VALIDATION_BASELINE")


def collect_baseline(
    duration_seconds: float,
    output: Path,
    *,
    session_id: str,
    notes: str,
    preview: bool = False,
    purpose: str = "TRAINING_BASELINE",
    co_reader=None,
    co2_reader=None,
    interval_seconds: float = DEFAULT_CONFIG.sampling_interval_seconds,
    clock=time.monotonic,
    sleep_fn=time.sleep,
) -> int:
    """Collect a new normal SENSOR session with a checksum and acquisition record."""
    validate_trial_id(session_id)
    if purpose not in BASELINE_PURPOSES or (preview and purpose != "TRAINING_BASELINE"):
        raise ValueError("Invalid baseline purpose for this collection mode")
    reserved = {"baseline_sensor_004": "TRAINING_BASELINE", "baseline_sensor_005": "VALIDATION_BASELINE"}
    if not preview and session_id.casefold() in reserved and purpose != reserved[session_id.casefold()]:
        raise ValueError(f"{session_id} requires purpose {reserved[session_id.casefold()]}")
    if not notes.strip():
        raise ValueError("Baseline notes must identify the physical session and normal conditions")
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be finite and positive")
    if (co_reader is None) != (co2_reader is None):
        raise ValueError("co_reader and co2_reader must be provided together")
    owns_readers = co_reader is None
    sidecar = manifest_path(output)
    if sidecar.exists():
        raise FileExistsError(f"Baseline manifest already exists: {sidecar}")
    output.parent.mkdir(parents=True, exist_ok=True)
    git_revision, git_dirty = git_metadata()
    start_utc = datetime.now(timezone.utc).isoformat()
    status = "FAILED"
    count = 0
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=BASELINE_FIELDS)
        writer.writeheader()
        stream.flush()
        try:
            if owns_readers:
                co_reader, co2_reader = _sensor_readers()
            try:
                if owns_readers:
                    co_reader.start()
                    co2_reader.open()
                started = clock()
                next_tick = started
                while clock() - started < duration_seconds:
                    reading = validate_reading(_sensor_reading(co_reader, co2_reader))
                    row = {**reading.as_dict(), "session_id": session_id, "sample_id": str(count)}
                    writer.writerow({field: row[field] for field in BASELINE_FIELDS})
                    stream.flush()
                    count += 1
                    next_tick += interval_seconds
                    sleep_fn(max(0.0, next_tick - clock()))
            finally:
                if owns_readers:
                    _close_sensor_readers(co_reader, co2_reader)
            status = "COMPLETED"
        except KeyboardInterrupt:
            status = "INTERRUPTED"
            print(f"Baseline collection interrupted safely after {count} samples.")
        finally:
            stream.flush()
            write_new_json(sidecar, {
                "baseline_schema_version": "1.0", "dataset_id": session_id, "session_id": session_id,
                "source": "SENSOR", "purpose": "BASELINE_PRECHECK" if preview else purpose,
                "status": status,
                "filename": output.name, "sha256": sha256_file(output), "sample_count": count,
                "sampling_interval_seconds": interval_seconds,
                "start_timestamp_utc": start_utc, "end_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "operator_notes": notes.strip(), "git_revision": git_revision, "git_dirty": git_dirty,
                "platform": platform.platform(),
            })
    return count


def run(output: Path, model_path: Path, control: Path,
        max_samples: int | None = None, lock_path: Path = Path("data/acquisition_service.lock"),
        sensor_readers_factory=None, sleep_fn=time.sleep, platform_name: str | None = None,
        *, trial_id: str | None = None, scenario_id: str | None = None,
        experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR, dataset_role: str = "UNASSIGNED",
        stabilization_dir: Path | None = None,
        clock=time.monotonic, clock_ns=time.monotonic_ns) -> None:
    if (trial_id is None) != (scenario_id is None):
        raise ValueError("Experiment logging requires both trial_id and scenario_id")
    if trial_id is not None:
        validate_trial_id(trial_id)
        if scenario_id not in SCENARIO_IDS:
            raise ValueError("Experiment logging requires scenario S1, S2, or S3")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    if stabilization_dir is not None and (trial_id is None or dataset_role != "TESTING"):
        raise ValueError("Post-handoff stabilization requires a TESTING trial")
    if stabilization_dir is not None and (experiments_dir / trial_id).exists():
        raise FileExistsError(f"Experiment trial already exists: {trial_id}")
    if (platform_name or os.name) == "nt":
        raise RuntimeError("SENSOR acquisition requires the Raspberry Pi runtime")
    detector = None
    model_status = "MODEL_UNAVAILABLE"
    try:
        detector = IsolationForestDetector.load(model_path, DEFAULT_CONFIG)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, EOFError) as exc:
        print(f"MODEL UNAVAILABLE: {exc}")
    else:
        model_status = "READY"
        if trial_id is not None and any(
            entry["session_id"].casefold() == trial_id.casefold()
            for entry in detector.artifact_manifest["training_datasets"]
        ):
            raise ValueError("Trial ID overlaps a training session")
    pipeline = SensorPipeline(detector, model_status=model_status, instrument=trial_id is not None)
    experiment_context = nullcontext()
    if trial_id is not None:
        experiment_context = open_experiment(
            trial_id=trial_id,
            scenario_id=scenario_id,
            source="SENSOR",
            config=pipeline.config,
            model_status=model_status,
            model_path=model_path,
            detector=detector,
            root=experiments_dir,
            dataset_role=dataset_role,
            custom_sensor_readers=sensor_readers_factory is not None,
        )
    paused = False
    index = 0
    with AcquisitionLock(lock_path), ExitStack() as contexts:
        experiment = contexts.enter_context(experiment_context) if stabilization_dir is None else None
        if experiment is not None:
            create_trial_events(experiments_dir / experiment.trial_id)
        try:
            co_reader, co2_reader = (sensor_readers_factory or _sensor_readers)()
            try:
                co_reader.start()
                co2_reader.open()
            except Exception:
                _close_sensor_readers(co_reader, co2_reader)
                raise
        except Exception as exc:
            if stabilization_dir is not None:
                raise RuntimeError(f"SENSOR ERROR before stabilization: {exc}") from exc
            stamp = datetime.now(timezone.utc)
            row = pipeline.process(SensorReading(
                stamp, time.monotonic(), None, None, valid=False, error=f"Sensor startup: {exc}",
            ))
            if experiment is None:
                _write_row(output, row)
            else:
                experiment.write_sample(row)
            raise RuntimeError(f"SENSOR ERROR: {exc}") from exc
        try:
            if stabilization_dir is not None:
                stabilize(stabilization_dir, trial_id, lambda: _sensor_reading(co_reader, co2_reader),
                          clock=clock, sleep=sleep_fn, config=pipeline.config)
                experiment = contexts.enter_context(experiment_context)
                create_trial_events(experiments_dir / experiment.trial_id)
            next_tick = clock()
            while max_samples is None or index < max_samples:
                command = read_command(control) if experiment is None else None
                if command:
                    if command.get("command") == "pause":
                        paused = True
                    if command.get("command") == "start":
                        paused = False
                    if command.get("command") == "reset":
                        pipeline.reset()
                if paused:
                    time.sleep(0.1)
                    continue
                if experiment is None:
                    row = pipeline.process(_sensor_reading(co_reader, co2_reader))
                    _write_row(output, row)
                else:
                    release = round(next_tick * NS_PER_SECOND)
                    deadline = release + round(DEFAULT_CONFIG.sampling_interval_seconds * NS_PER_SECOND)
                    started = clock_ns()
                    reading = _sensor_reading(co_reader, co2_reader)
                    acquired = clock_ns()
                    row = pipeline.process(reading)
                    processed = clock_ns()
                    experiment.write_sample(row)
                    finished = clock_ns()
                    experiment.write_cycle_timing(CycleTiming(
                        index, release, deadline, started, acquired, processed, finished,
                    ))
                index += 1
                if experiment is not None and index == max_samples:
                    break
                next_tick += DEFAULT_CONFIG.sampling_interval_seconds
                sleep_fn(max(0.0, next_tick - clock()))
        finally:
            _close_sensor_readers(co_reader, co2_reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sensor", "collect-baseline", "baseline-preview"), default="sensor")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("data/models/isolation_forest.joblib"))
    parser.add_argument("--control", type=Path, default=Path("data/acquisition_control.json"))
    parser.add_argument("--lock", type=Path, default=Path("data/acquisition_service.lock"))
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--duration", type=float, help="Baseline collection duration in seconds")
    parser.add_argument("--session-id", help="Unique physical baseline session ID")
    parser.add_argument("--baseline-notes", help="Operator, hardware and normal-condition evidence for the baseline")
    parser.add_argument("--baseline-purpose", choices=BASELINE_PURPOSES, help="Dataset purpose for collect-baseline")
    parser.add_argument("--trial-id", help="Enable experiment logging with this unique trial ID")
    parser.add_argument("--scenario-id", choices=SCENARIO_IDS, help="Physical scenario identity")
    parser.add_argument("--dataset-role", choices=TRIAL_ROLES, default="UNASSIGNED")
    parser.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--stabilization-dir", type=Path, help="Seal post-handoff SENSOR evidence before a TESTING trial")
    args = parser.parse_args()
    if args.baseline_purpose is not None and args.mode != "collect-baseline":
        parser.error("--baseline-purpose requires --mode collect-baseline")
    if (args.trial_id is None) != (args.scenario_id is None):
        parser.error("--trial-id and --scenario-id must be supplied together")
    if args.dataset_role != "UNASSIGNED" and args.trial_id is None:
        parser.error("--dataset-role requires an experiment trial")
    if args.stabilization_dir is not None and (args.mode != "sensor" or args.dataset_role != "TESTING"):
        parser.error("--stabilization-dir requires --mode sensor and --dataset-role TESTING")
    if args.mode in ("collect-baseline", "baseline-preview"):
        if args.trial_id is not None or args.max_samples is not None:
            parser.error("Baseline collection uses --session-id and --duration")
        if args.duration is None or not args.session_id or not args.baseline_notes or args.output is None:
            parser.error("Baseline collection requires --duration, --session-id, --baseline-notes and --output")
        if os.name == "nt":
            parser.exit(1, "Baseline collection requires the Raspberry Pi runtime\n")
        with AcquisitionLock(args.lock):
            collect_baseline(
                args.duration, args.output, session_id=args.session_id, notes=args.baseline_notes,
                preview=args.mode == "baseline-preview",
                purpose=args.baseline_purpose or "TRAINING_BASELINE",
            )
        return
    if args.duration is not None or args.session_id is not None or args.baseline_notes is not None:
        parser.error("Baseline arguments require --mode collect-baseline")
    run(
        args.output or DEFAULT_LIVE_OUTPUT, args.model, args.control, args.max_samples, args.lock,
        trial_id=args.trial_id, scenario_id=args.scenario_id, experiments_dir=args.experiments_dir,
        dataset_role=args.dataset_role, stabilization_dir=args.stabilization_dir,
    )


if __name__ == "__main__":
    main()
