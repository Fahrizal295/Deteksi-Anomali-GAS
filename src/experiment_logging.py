"""Write one versioned experiment CSV and its manifest per trial."""

from __future__ import annotations

import csv
import json
import platform
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TextIO

from .anomaly_detector import IsolationForestDetector
from .config import PipelineConfig
from .cycle_timing import CycleTiming, TIMING_FIELDS, TIMING_FILE, timing_configuration
from .models import LIVE_FIELDS
from .preprocessing import CO_FRAME_POLICY_ID
from .provenance import git_metadata, read_json, sha256_file, verify_sha256, write_new_json
from .sensors.stcc4 import STCC4Reader
from .sensors.ze07_co import ZE07COReader

EXPERIMENT_SCHEMA_VERSION = "1.2"
LEGACY_EXPERIMENT_SCHEMA_VERSION = "1.0"
SEALED_EXPERIMENT_SCHEMAS = ("1.1", EXPERIMENT_SCHEMA_VERSION)
TRIAL_INTEGRITY = "trial.integrity.json"
EXPERIMENT_DATASET_SCHEMA_VERSION = "1.0"
TRIAL_ROLES = ("UNASSIGNED", "PILOT", "TESTING")
TRAINING_DATASET_FIELDS = (
    "dataset_id", "session_id", "sha256", "first_timestamp_utc", "last_timestamp_utc", "feature_ready_count",
)
DEFAULT_EXPERIMENTS_DIR = Path("data/experiments")
SCENARIO_IDS = ("S1", "S2", "S3", "S4")
INSTRUMENTATION_FIELDS = (
    "preprocessing_ms",
    "inference_ms",
    "status_ms",
    "processing_total_ms",
    "inference_ready_rows",
    "history_size",
    "if_prediction",
    "decision_timestamp",
    "decision_monotonic_ns",
)
EXPERIMENT_FIELDS = LIVE_FIELDS + ("scenario_id", "trial_id", "sample_index") + INSTRUMENTATION_FIELDS

_TRIAL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_DEVICE_NAME = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.IGNORECASE)


def validate_trial_id(trial_id: str) -> None:
    if not _TRIAL_ID.fullmatch(trial_id) or _DEVICE_NAME.fullmatch(trial_id):
        raise ValueError("trial_id must contain 1 to 64 letters, digits, underscores or hyphens, "
                         "start with a letter or digit, and avoid Windows device names")


def _model_sha256(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:
        return None


def _hardware_platform() -> str:
    try:
        model = Path("/proc/device-tree/model").read_bytes().rstrip(b"\x00").decode()
    except (OSError, UnicodeError):
        model = ""
    return model or platform.machine()


def _optional_dependency_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def verify_trial_integrity(folder: Path, manifest: dict) -> dict | None:
    schema = manifest["experiment_schema_version"]
    if schema == LEGACY_EXPERIMENT_SCHEMA_VERSION:
        if (folder / TRIAL_INTEGRITY).exists():
            raise ValueError("Trial seal is incompatible with legacy manifest")
        return None
    if not (folder / TRIAL_INTEGRITY).is_file():
        raise ValueError("Missing trial checksum seal")
    seal = read_json(folder / TRIAL_INTEGRITY)
    if (seal.get("schema_version"), seal.get("source"), seal.get("trial_id"), seal.get("trial_status")) != (
        "1.1" if schema == EXPERIMENT_SCHEMA_VERSION else "1.0", "SENSOR", manifest["trial_id"], manifest["trial_status"]
    ):
        raise ValueError("Trial checksum seal identity mismatch")
    verify_sha256(folder / "manifest.json", seal.get("manifest_sha256"))
    if seal.get("samples_sha256") != manifest.get("dataset_sha256"):
        raise ValueError("Trial manifest and seal disagree about samples SHA-256")
    verify_sha256(folder / "samples.csv", seal.get("samples_sha256"))
    if schema == EXPERIMENT_SCHEMA_VERSION:
        if manifest.get("cycle_timing") != timing_configuration(manifest["sampling_interval_seconds"]):
            raise ValueError("Missing or incompatible cycle timing configuration")
        if seal.get("timing_ledger_sha256") != manifest.get("timing_ledger_sha256"):
            raise ValueError("Trial manifest and seal disagree about cycle timing SHA-256")
        verify_sha256(folder / TIMING_FILE, seal.get("timing_ledger_sha256"))
    return seal


class ExperimentLogger:
    def __init__(self, stream: TextIO, timing_stream: TextIO, *, trial_id: str, scenario_id: str, source: str):
        self._stream = stream
        self._writer = csv.DictWriter(stream, EXPERIMENT_FIELDS, extrasaction="ignore")
        self._timing_stream = timing_stream
        self._timing_writer = csv.DictWriter(timing_stream, TIMING_FIELDS)
        self.trial_id = trial_id
        self.scenario_id = scenario_id
        self.source = source
        self.sample_count = 0
        self.valid_sample_count = 0
        self.timing_record_count = 0
        self._last_timed_sample = -1
        self._writer.writeheader()
        stream.flush()
        self._timing_writer.writeheader()
        timing_stream.flush()

    def write_sample(self, row: Mapping[str, object]) -> None:
        if row.get("source") != self.source:
            raise ValueError("Sample source does not match the trial manifest")
        missing = set(INSTRUMENTATION_FIELDS).difference(row)
        if missing:
            raise ValueError(f"Missing instrumented sample fields: {', '.join(sorted(missing))}")
        if not isinstance(row.get("valid"), bool):
            raise ValueError("Sample valid flag must be a boolean")
        self._writer.writerow({
            **row,
            "scenario_id": self.scenario_id,
            "trial_id": self.trial_id,
            "sample_index": self.sample_count,
        })
        self._stream.flush()
        self.sample_count += 1
        self.valid_sample_count += row["valid"] is True

    def write_cycle_timing(self, timing: CycleTiming) -> None:
        index = self.sample_count - 1
        if index <= self._last_timed_sample:
            raise ValueError("Cycle timing requires a new flushed sample")
        self._timing_writer.writerow({"trial_id": self.trial_id, "sample_index": index, **asdict(timing)})
        self._timing_stream.flush()
        self.timing_record_count += 1
        self._last_timed_sample = index


@contextmanager
def open_experiment(
    *,
    trial_id: str,
    scenario_id: str,
    source: str,
    config: PipelineConfig,
    model_status: str,
    model_path: Path,
    detector: object = None,
    root: Path = DEFAULT_EXPERIMENTS_DIR,
    dataset_role: str = "UNASSIGNED",
    custom_sensor_readers: bool = False,
) -> Iterator[ExperimentLogger]:
    """Claim a new trial directory and finalize its manifest on exit."""
    validate_trial_id(trial_id)
    if scenario_id not in SCENARIO_IDS:
        raise ValueError(f"scenario_id must be one of {', '.join(SCENARIO_IDS)}")
    if source != "SENSOR":
        raise ValueError("Experiments require source SENSOR")
    if dataset_role not in TRIAL_ROLES:
        raise ValueError("Experiment dataset role must be UNASSIGNED, PILOT or TESTING")
    git_commit, git_dirty = git_metadata()
    trial_dir = root / trial_id
    root.mkdir(parents=True, exist_ok=True)
    try:
        trial_dir.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f"Experiment trial already exists: {trial_id}") from exc

    manifest_path = trial_dir / "manifest.json"
    forest = detector if isinstance(detector, IsolationForestDetector) else None
    artifact = getattr(forest, "artifact_manifest", None)
    manifest = {
        "experiment_schema_version": EXPERIMENT_SCHEMA_VERSION,
        "trial_id": trial_id,
        "scenario_id": scenario_id,
        "dataset_role": dataset_role,
        "source": source,
        "dataset_schema_version": EXPERIMENT_DATASET_SCHEMA_VERSION,
        "dataset_sha256": None,
        "start_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "end_timestamp_utc": None,
        "trial_status": "RUNNING",
        "sampling_interval_seconds": config.sampling_interval_seconds,
        "cycle_timing": timing_configuration(config.sampling_interval_seconds),
        "timing_ledger_sha256": None,
        "timing_record_count": 0,
        "moving_average_window": config.moving_average_window,
        "preprocessing_policy_id": CO_FRAME_POLICY_ID,
        "co_max_frame_age_seconds": config.ze07_freshness_timeout_seconds,
        "sensor_configuration": {"adapter": "CUSTOM_NOT_ATTESTED"} if custom_sensor_readers else {
            "ZE07-CO": {"transport": "UART", "port": ZE07COReader.PORT, "baud": ZE07COReader.BAUDRATE},
            "STCC4": {"transport": "I2C", "bus": 1, "address": STCC4Reader.DEFAULT_ADDRESS,
                      "measurement": "continuous", "calibration_state": "NOT_READ"},
        },
        "co_threshold_ppm": config.co_threshold_ppm,
        "co2_threshold_ppm": config.co2_threshold_ppm,
        "model_status": model_status,
        "model_filename": model_path.name,
        "model_sha256": artifact["model_sha256"] if artifact else _model_sha256(model_path),
        "training_datasets": [
            {key: dataset[key] for key in TRAINING_DATASET_FIELDS} for dataset in artifact["training_datasets"]
        ] if artifact else None,
        "model_training_plan_sha256": artifact.get("training_plan_sha256") if artifact else None,
        "model_dataset_registry_sha256": artifact.get("dataset_registry_sha256") if artifact else None,
        "model_id": artifact["model_id"] if artifact else None,
        "model_schema_version": forest.schema_version if forest is not None else None,
        "model_preprocessing": forest.preprocessing_config if forest is not None else None,
        "model_type": type(forest.model).__name__ if forest is not None else None,
        "model_feature_names": list(forest.feature_names) if forest is not None else None,
        "isolation_forest_config": forest.model.get_params(deep=False) if forest is not None else None,
        "python_version": platform.python_version(),
        "scikit_learn_version": version("scikit-learn"),
        "numpy_version": version("numpy"),
        "pandas_version": version("pandas"),
        "joblib_version": version("joblib"),
        "sensor_dependency_versions": {
            package: _optional_dependency_version(package) for package in ("pyserial", "smbus2")
        },
        "os": platform.platform(),
        "hardware_platform": _hardware_platform(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "sample_count": 0,
        "valid_sample_count": 0,
        "invalid_sample_count": 0,
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")

    logger = None
    trial_status = "FAILED"
    try:
        with (
            (trial_dir / "samples.csv").open("x", newline="", encoding="utf-8") as stream,
            (trial_dir / TIMING_FILE).open("x", newline="", encoding="utf-8") as timing_stream,
        ):
            logger = ExperimentLogger(stream, timing_stream, trial_id=trial_id, scenario_id=scenario_id, source=source)
            yield logger
        trial_status = "COMPLETED"
    except KeyboardInterrupt:
        trial_status = "INTERRUPTED"
        raise
    finally:
        samples = logger.sample_count if logger is not None else 0
        valid = logger.valid_sample_count if logger is not None else 0
        dataset = trial_dir / "samples.csv"
        digest = sha256_file(dataset) if dataset.is_file() else None
        timing_path = trial_dir / TIMING_FILE
        timing_digest = sha256_file(timing_path) if timing_path.is_file() else None
        manifest.update(
            end_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            trial_status=trial_status,
            sample_count=samples,
            valid_sample_count=valid,
            invalid_sample_count=samples - valid,
            dataset_sha256=digest,
            timing_ledger_sha256=timing_digest,
            timing_record_count=logger.timing_record_count if logger is not None else 0,
        )
        temporary = trial_dir / "manifest.json.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        temporary.replace(manifest_path)
        if digest is not None and timing_digest is not None:
            write_new_json(trial_dir / TRIAL_INTEGRITY, {
                "schema_version": "1.1", "trial_id": trial_id, "source": source, "trial_status": trial_status,
                "manifest_sha256": sha256_file(manifest_path), "samples_sha256": digest,
                "timing_ledger_sha256": timing_digest,
            })
