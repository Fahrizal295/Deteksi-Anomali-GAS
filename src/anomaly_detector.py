"""Isolation Forest artifact validation and causal inference."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_CONFIG, PipelineConfig
from .feature_extraction import FEATURE_COLUMNS, model_matrix
from .preprocessing import CO_FRAME_POLICY_ID
from .provenance import explicit_utc, has_sha256, manifest_path, read_json

MODEL_SCHEMA_VERSION = "4.0"


class ModelCompatibilityError(ValueError):
    """Raised when a persisted model cannot be used by the active pipeline."""


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
    }


def _validate_provenance(record: dict) -> None:
    try:
        datasets = record["training_datasets"]
        testing = record["testing_session_ids"]
        validation = record.get("validation_session_ids", [])
        pilot = record.get("pilot_session_ids", [])
        valid = (
            record["training_source"] == "SENSOR"
            and isinstance(record["model_id"], str) and bool(record["model_id"].strip())
            and explicit_utc(record["training_timestamp_utc"]) is not None
            and re.fullmatch(r"[0-9a-f]{40,64}", record["git_revision"]) is not None
            and type(record["git_dirty"]) is bool
            and type(record["training_sample_count"]) is int and record["training_sample_count"] >= 2
            and isinstance(datasets, list) and bool(datasets)
            and isinstance(testing, list) and bool(testing)
            and isinstance(validation, list) and isinstance(pilot, list)
            and all(isinstance(session, str) and session for session in testing + validation + pilot)
            and all(
                isinstance(item["dataset_id"], str) and item["dataset_id"]
                and isinstance(item["session_id"], str) and item["session_id"]
                and has_sha256(item["sha256"])
                and type(item["feature_ready_count"]) is int and item["feature_ready_count"] > 0
                and explicit_utc(item["first_timestamp_utc"]) <= explicit_utc(item["last_timestamp_utc"])
                for item in datasets
            )
        )
        train_ids = {item["session_id"].casefold() for item in datasets}
        held_out = testing + validation + pilot
        held_out_ids = {session.casefold() for session in held_out}
        valid = (
            valid and len(train_ids) == len(datasets)
            and len({item["dataset_id"].casefold() for item in datasets}) == len(datasets)
            and len({item["sha256"] for item in datasets}) == len(datasets)
            and len(held_out_ids) == len(held_out)
            and train_ids.isdisjoint(held_out_ids)
            and {item["dataset_id"].casefold() for item in datasets}.isdisjoint(held_out_ids)
            and sum(item["feature_ready_count"] for item in datasets) == record["training_sample_count"]
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        valid = False
    if not valid:
        raise ModelCompatibilityError("Missing or invalid SENSOR training provenance in model manifest")


class IsolationForestDetector:
    """Fit on approved normal data and score later observations independently."""

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=config.isolation_forest_estimators,
            contamination=config.isolation_forest_contamination,
            random_state=config.isolation_forest_random_state,
        )
        self.is_fitted = False
        self.schema_version = MODEL_SCHEMA_VERSION
        self.feature_names = tuple(FEATURE_COLUMNS)
        self.preprocessing_config = self._preprocessing_config(config)

    @staticmethod
    def _preprocessing_config(config: PipelineConfig) -> dict[str, object]:
        return {
            "moving_average_window": config.moving_average_window,
            "sampling_interval_seconds": config.sampling_interval_seconds,
            "co_frame_policy_id": CO_FRAME_POLICY_ID,
            "co_max_frame_age_seconds": config.ze07_freshness_timeout_seconds,
        }

    def validate_compatibility(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        for field, expected in (
            ("schema_version", MODEL_SCHEMA_VERSION),
            ("feature_names", tuple(FEATURE_COLUMNS)),
            ("preprocessing_config", self._preprocessing_config(config)),
        ):
            if getattr(self, field, None) != expected:
                raise ModelCompatibilityError(f"Incompatible model metadata for {field}, expected {expected!r}")
        if (
            not getattr(self, "is_fitted", False)
            or not isinstance(getattr(self, "model", None), IsolationForest)
            or not isinstance(getattr(self, "scaler", None), StandardScaler)
            or getattr(self.model, "n_features_in_", None) != len(FEATURE_COLUMNS)
            or getattr(self.scaler, "n_features_in_", None) != len(FEATURE_COLUMNS)
        ):
            raise ModelCompatibilityError("Model and scaler must be fitted to the active feature set")

    def fit(self, training_frame) -> IsolationForestDetector:
        matrix = model_matrix(training_frame)
        if len(matrix) < 2:
            raise ValueError("At least two feature-ready samples are required for training")
        self.scaler.fit(matrix)
        self.model.fit(self.scaler.transform(matrix))
        self.is_fitted = True
        self.validate_compatibility(self.config)
        return self

    def predict(self, frame):
        if not self.is_fitted:
            raise RuntimeError("Detector must be fitted before inference")
        self.validate_compatibility(self.config)
        result = frame.copy()
        result["anomaly_score"] = np.nan
        result["is_anomaly"] = False
        ready = result["feature_ready"]
        matrix = result.loc[ready, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        if len(matrix):
            scaled = self.scaler.transform(matrix)
            result.loc[ready, "anomaly_score"] = self.model.decision_function(scaled)
            result.loc[ready, "is_anomaly"] = self.model.predict(scaled) == -1
        return result

    def save(self, path: str | Path, provenance: dict) -> Path:
        self.validate_compatibility(self.config)
        target = Path(path)
        sidecar = manifest_path(target)
        record = {
            **provenance,
            "schema_version": MODEL_SCHEMA_VERSION,
            "model_filename": target.name,
            "feature_names": list(self.feature_names),
            "preprocessing_config": self.preprocessing_config,
            "scaler_configuration": self.scaler.get_params(deep=False),
            "isolation_forest_parameters": self.model.get_params(deep=False),
            "dependency_versions": _runtime_versions(),
        }
        _validate_provenance(record)
        if int(self.scaler.n_samples_seen_) != record["training_sample_count"]:
            raise ModelCompatibilityError("Training sample count differs from the fitted scaler")
        if sidecar.exists():
            raise FileExistsError(f"Model manifest already exists: {sidecar}")
        self.training_provenance = record
        buffer = io.BytesIO()
        joblib.dump(self, buffer)
        raw = buffer.getvalue()
        artifact = {**record, "model_sha256": hashlib.sha256(raw).hexdigest()}
        payload = json.dumps(artifact, indent=2, allow_nan=False) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            with target.open("xb") as stream:
                created.append(target)
                stream.write(raw)
            with sidecar.open("x", encoding="utf-8") as stream:
                created.append(sidecar)
                stream.write(payload)
        except BaseException:
            for output in reversed(created):
                output.unlink(missing_ok=True)
            raise
        return sidecar

    @classmethod
    def load(cls, path: str | Path, config: PipelineConfig = DEFAULT_CONFIG) -> IsolationForestDetector:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Model file not found: {target}")
        try:
            record = read_json(manifest_path(target))
        except (OSError, ValueError) as exc:
            raise ModelCompatibilityError(f"SENSOR model manifest is missing or unreadable for {target.name}") from exc
        _validate_provenance(record)
        expected = cls(config)
        for field, value in (
            ("schema_version", MODEL_SCHEMA_VERSION), ("model_filename", target.name),
            ("feature_names", list(FEATURE_COLUMNS)),
            ("preprocessing_config", expected.preprocessing_config),
            ("scaler_configuration", expected.scaler.get_params(deep=False)),
            ("isolation_forest_parameters", expected.model.get_params(deep=False)),
        ):
            if record.get(field) != value:
                raise ModelCompatibilityError(f"Incompatible model manifest field: {field}")
        runtime = _runtime_versions()
        training_versions = record.get("dependency_versions")
        if not isinstance(training_versions, dict) or set(runtime) != set(training_versions):
            raise ModelCompatibilityError("Incomplete dependency versions in model manifest")
        for pkg, actual in runtime.items():
            trained = training_versions[pkg]
            if not isinstance(trained, str) or (
                trained.split(".")[:2] != actual.split(".")[:2] if pkg == "python" else trained != actual
            ):
                raise ModelCompatibilityError(f"Incompatible {pkg} version, training {trained!r}, runtime {actual!r}")
        raw = target.read_bytes()
        digest = record.get("model_sha256")
        if not has_sha256(digest) or hashlib.sha256(raw).hexdigest() != digest:
            raise ModelCompatibilityError("Model SHA-256 does not match the SENSOR manifest")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                detector = joblib.load(io.BytesIO(raw))
        except Exception as exc:
            raise ModelCompatibilityError("Cannot deserialize the verified local model file") from exc
        if not isinstance(detector, cls):
            raise ModelCompatibilityError("Saved object is not an IsolationForestDetector")
        detector.validate_compatibility(config)
        embedded = {key: value for key, value in record.items() if key != "model_sha256"}
        if (
            getattr(detector, "training_provenance", None) != embedded
            or detector.model.get_params(deep=False) != record["isolation_forest_parameters"]
            or detector.scaler.get_params(deep=False) != record["scaler_configuration"]
            or getattr(detector.scaler, "n_samples_seen_", None) != record["training_sample_count"]
        ):
            raise ModelCompatibilityError("Model contents disagree with the SENSOR manifest")
        detector.artifact_manifest = record
        return detector
