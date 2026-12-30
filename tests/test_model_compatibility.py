import json

import pytest

from src.anomaly_detector import IsolationForestDetector, MODEL_SCHEMA_VERSION, ModelCompatibilityError
from src.provenance import manifest_path, sha256_file
from tests.sensor_fixtures import fitted_detector


@pytest.fixture
def model_artifact(tmp_path):
    detector = fitted_detector()
    count = int(detector.scaler.n_samples_seen_)
    path = tmp_path / "model.joblib"
    detector.save(path, {
        "training_source": "SENSOR", "model_id": "fixture-if",
        "training_timestamp_utc": "2026-01-01T00:00:00+00:00",
        "git_revision": "a" * 40, "git_dirty": False,
        "testing_session_ids": ["evaluation-1"], "training_sample_count": count,
        "training_datasets": [{
            "dataset_id": "baseline-1", "session_id": "baseline-1", "sha256": "b" * 64,
            "feature_ready_count": count, "first_timestamp_utc": "2025-01-01T00:00:00+00:00",
            "last_timestamp_utc": "2025-01-01T00:01:40+00:00",
        }],
    })
    return path


def test_persisted_model_round_trip_contains_schema_metadata(model_artifact):
    loaded = IsolationForestDetector.load(model_artifact)
    assert loaded.schema_version == MODEL_SCHEMA_VERSION
    assert loaded.feature_names == ("co_ma", "co2_ma")
    assert loaded.artifact_manifest["training_source"] == "SENSOR"
    assert loaded.artifact_manifest["model_sha256"] == sha256_file(model_artifact)
    assert loaded.model.n_features_in_ == 2


def test_legacy_model_without_metadata_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "legacy.joblib"
    path.write_bytes(b"legacy model bytes")
    monkeypatch.setattr("src.anomaly_detector.joblib.load", lambda *a: pytest.fail("Unverified model was loaded"))
    with pytest.raises(ModelCompatibilityError, match="manifest is missing"):
        IsolationForestDetector.load(path)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("feature_names", ["co2_ma", "co_ma"], "feature_names"),
    ("training_source", "DUMMY", "SENSOR training provenance"),
    ("model_sha256", "0" * 64, "SHA-256"),
    ("testing_session_ids", ["BASELINE-1"], "SENSOR training provenance"),
])
def test_rejects_unverified_manifest_before_deserializing(model_artifact, monkeypatch, field, value, message):
    sidecar = manifest_path(model_artifact)
    content = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**content, field: value}), encoding="utf-8")
    monkeypatch.setattr("src.anomaly_detector.joblib.load", lambda *a: pytest.fail("Unverified model was loaded"))
    with pytest.raises(ModelCompatibilityError, match=message):
        IsolationForestDetector.load(model_artifact)


def test_model_runtime_dependency_mismatch_is_reported(model_artifact):
    sidecar = manifest_path(model_artifact)
    content = json.loads(sidecar.read_text())
    content["dependency_versions"]["scikit-learn"] = "0.0"
    sidecar.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ModelCompatibilityError, match="Incompatible scikit-learn version"):
        IsolationForestDetector.load(model_artifact)


def test_sidecar_cannot_change_embedded_sensor_model_provenance(model_artifact):
    sidecar = manifest_path(model_artifact)
    content = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**content, "model_id": "different"}), encoding="utf-8")
    with pytest.raises(ModelCompatibilityError, match="contents disagree"):
        IsolationForestDetector.load(model_artifact)
