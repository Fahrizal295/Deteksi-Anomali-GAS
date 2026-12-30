import csv
import json
from datetime import datetime, timedelta, timezone

import pytest

from src.anomaly_detector import MODEL_SCHEMA_VERSION, IsolationForestDetector, ModelCompatibilityError
from src.baseline_policy_review import review_session
from src.config import DEFAULT_CONFIG
from src.feature_extraction import FEATURE_COLUMNS
from src.offline_training import review_training_plan, train_from_plan
from src.provenance import manifest_path, sha256_file


@pytest.fixture
def baseline(tmp_path):
    def create(session_id="baseline-1", *, offset=0, rows=12, changes=None, metadata=None):
        path = tmp_path / f"{session_id}.csv"
        start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=offset)
        entries = [{
            "timestamp": (start + timedelta(seconds=i)).isoformat(), "co_ppm": 0.5 + (i % 3),
            "co2_ppm": 391 + (i % 5), "source": "SENSOR", "session_id": session_id, "sample_id": i,
            "valid": True, "co_valid": True, "co2_valid": True, "co_is_fresh": True, "co_is_expired": False,
            "co2_status": 0, "co_frame_state": "FRESH", "co_age_seconds": 0.2, "co_frame_id": i + 1,
            "error": "", "co_error": "", "co2_error": "", **(changes or {}).get(i, {}),
        } for i in range(rows)]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, tuple(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
        manifest_path(path).write_text(json.dumps({
            "baseline_schema_version": "1.0", "source": "SENSOR", "purpose": "TRAINING_BASELINE",
            "status": "COMPLETED", "dataset_id": session_id, "session_id": session_id, "filename": path.name,
            "sampling_interval_seconds": 1, "sample_count": rows, "sha256": sha256_file(path),
            "start_timestamp_utc": start.isoformat(), "end_timestamp_utc": (start + timedelta(seconds=rows)).isoformat(),
            "operator_notes": "Physical session metadata fixture used only in this test", **(metadata or {}),
        }), encoding="utf-8")
        return path
    return create


def plan_for(tmp_path, *baselines, **changes):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "plan_schema_version": "1.0", "training_datasets": [p.name for p in baselines],
        "testing_session_ids": ["test-session"], **changes,
    }), encoding="utf-8")
    return plan


def test_baseline_can_be_reviewed_before_training(tmp_path, baseline):
    plan = plan_for(tmp_path, baseline())
    report = review_training_plan(plan)
    assert report["training_datasets"][0]["sample_count"] == 12
    assert report["training_sample_count"] == 7
    assert report["ready_to_fit"]
    with pytest.raises(PermissionError, match="Review the training plan"):
        train_from_plan(plan, tmp_path / "model.joblib", model_id="fixture-model")
    assert not (tmp_path / "model.joblib").exists()


@pytest.mark.parametrize(("changes", "metadata", "message"), [
    ({0: {"source": "DUMMY"}}, {}, "source must be SENSOR"),
    ({0: {"session_id": "other"}}, {}, "session_id must match"),
    ({1: {"sample_id": 0}}, {}, "duplicate or out-of-order"),
    ({}, {"purpose": "TEST"}, "completed SENSOR baseline"),
    ({}, {"source": "DUMMY"}, "completed SENSOR baseline"),
    ({}, {"status": "INTERRUPTED"}, "completed SENSOR baseline"),
    ({2: {"timestamp": "2026-01-01T00:00:02"}}, {}, "explicit UTC offset"),
])
def test_rejects_unverified_or_non_sensor_baseline(tmp_path, baseline, changes, metadata, message):
    plan = plan_for(tmp_path, baseline(changes=changes, metadata=metadata))
    with pytest.raises(ValueError, match=message):
        review_training_plan(plan)


def test_reused_is_eligible_and_expired_is_excluded(tmp_path, baseline):
    path = baseline(changes={
        10: {"co_is_fresh": False, "co_frame_state": "REUSED", "co_age_seconds": 1.5, "co_frame_id": 10},
        11: {"co_is_expired": True, "co_frame_state": "EXPIRED"},
    })
    report = review_training_plan(plan_for(tmp_path, path))["training_datasets"][0]
    assert report["sample_count"] == 12
    assert report["exclusion_counts"] == {"CO_FRAME_EXPIRED": 1}
    assert report["feature_ready_count"] == 6


def test_policy_replay_excludes_bad_frames_and_checks_integrity_without_fitting(baseline):
    path = baseline(changes={
        3: {"co_frame_state": "REUSED", "co_is_fresh": False, "co_age_seconds": 1.5, "co_frame_id": 3},
        4: {"co_age_seconds": 1.500001},
        5: {"co_age_seconds": ""},
        6: {"co2_ppm": ""},
        7: {"co_valid": False},
        8: {"co_error": "ZE07-CO checksum error"},
        9: {"co2_error": "STCC4 CRC error"},
    })
    raw, manifest = path.read_bytes(), manifest_path(path).read_bytes()
    report = review_session(path)
    assert report["excluded_samples"] == {
        "INVALID_CO_FRAME_AGE": 2, "INVALID_CONCENTRATION": 1, "INVALID_SENSOR_SAMPLE": 3,
    }
    assert report["candidates_before_warmup"] == 6
    assert report["candidates_after_warmup"] == 1
    assert report["distinct_co_frame_ids"] == 5
    assert report["reused_candidate_cycles"] == 1
    assert report["training_inference_parity"]
    assert report["sha256_before"] == report["sha256_after"]
    assert (path.read_bytes(), manifest_path(path).read_bytes()) == (raw, manifest)


def test_review_warmup_restarts_at_each_baseline_boundary(tmp_path, baseline):
    first = baseline("one", rows=7)
    second = baseline("two", rows=8, offset=60)
    plan = plan_for(tmp_path, first, second)
    assert [r["feature_ready_count"] for r in review_training_plan(plan)["training_datasets"]] == [2, 3]
    for path in (first, second):
        report = review_session(path)
        assert report["training_inference_parity"]
        assert report["candidates_before_warmup"] - report["candidates_after_warmup"] == 5


def test_official_plan_keeps_validation_pilot_and_final_out_of_fit(tmp_path, baseline, monkeypatch):
    training = [baseline(f"baseline_sensor_{index:03d}", offset=index*60) for index in range(1, 5)]
    validation, pilot, final = baseline("baseline_sensor_005"), baseline("pilot-a"), baseline("final-a")
    roles = dict(plan_schema_version="1.1", validation_session_ids=["baseline_sensor_005"],
                 pilot_session_ids=["pilot-a"], testing_session_ids=["final-a"])
    plan = plan_for(tmp_path, *training, **roles)
    report = review_training_plan(plan)
    assert not report["ready_to_fit"]  # Official fitting requires a verified registry.
    assert report["training_sample_count"] == 28
    assert report["validation_session_ids"] == ["baseline_sensor_005"]
    for holdout in (validation, pilot, final):
        with pytest.raises(ValueError, match="independent normal validation|reserved testing session"):
            review_training_plan(plan_for(tmp_path, *training, holdout, **roles))
    with pytest.raises(ValueError, match="must be disjoint"):
        review_training_plan(plan_for(tmp_path, *training, **{**roles, "pilot_session_ids": ["FINAL-a"]}))
    monkeypatch.setattr(IsolationForestDetector, "fit", lambda *_: pytest.fail("Unexpected fitting"))
    incomplete = plan_for(tmp_path, *training[:3], **roles)
    with pytest.raises(ValueError, match="complete approved split"):
        train_from_plan(incomplete, tmp_path / "guard.joblib", model_id="guard", approved=True)


@pytest.mark.parametrize(("schema", "policy_id", "message"), [
    ("3.0", "legacy-fresh-only", "schema_version"),
    (MODEL_SCHEMA_VERSION, "legacy-fresh-only", "preprocessing_config"),
])
def test_loader_rejects_an_incompatible_policy_before_deserialization(tmp_path, monkeypatch, schema, policy_id, message):
    path = tmp_path / "unloadable.joblib"
    path.write_bytes(b"local test sentinel, not a fitted model")
    detector = IsolationForestDetector(DEFAULT_CONFIG)
    manifest_path(path).write_text(json.dumps({
        "schema_version": schema, "model_filename": path.name, "feature_names": list(FEATURE_COLUMNS),
        "preprocessing_config": {**detector.preprocessing_config, "co_frame_policy_id": policy_id},
        "training_source": "SENSOR", "model_id": "test", "training_timestamp_utc": "2026-01-01T00:00:00Z",
        "git_revision": "a" * 40, "git_dirty": False, "training_sample_count": 2,
        "training_datasets": [{"dataset_id": "x", "session_id": "x", "sha256": "b" * 64,
                               "feature_ready_count": 2, "first_timestamp_utc": "2026-01-01T00:00:00Z",
                               "last_timestamp_utc": "2026-01-01T00:00:05Z"}],
        "testing_session_ids": ["test-session"],
    }), encoding="utf-8")
    monkeypatch.setattr("src.anomaly_detector.joblib.load", lambda *_: pytest.fail("Unexpected deserialization"))
    with pytest.raises(ModelCompatibilityError, match=message):
        IsolationForestDetector.load(path)


def test_baseline_reports_accepted_statuses_and_excludes_nonfinite_or_invalid(tmp_path, baseline):
    path = baseline(changes={6: {"co2_status": 256}, 7: {"co2_status": 4},
                             8: {"co_ppm": "inf"}, 9: {"co2_valid": False}})
    report = review_training_plan(plan_for(tmp_path, path))["training_datasets"][0]
    assert report["stcc4_status_counts"] == {"0x0000": 10, "0x0100": 1, "0x0004": 1}
    assert report["exclusion_counts"] == {
        "INVALID_STCC4_STATUS": 1, "INVALID_CONCENTRATION": 1, "INVALID_SENSOR_SAMPLE": 1,
    }


def test_rejects_changed_baseline_sha256(tmp_path, baseline):
    path = baseline()
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="matching SHA-256"):
        review_training_plan(plan_for(tmp_path, path))


def test_rejects_session_or_dataset_hash_shared_with_evaluation(tmp_path, baseline):
    path = baseline()
    with pytest.raises(ValueError, match="reserved testing session"):
        review_training_plan(plan_for(tmp_path, path, testing_session_ids=["BASELINE-1"]))
    with pytest.raises(ValueError, match="overlapping training/testing dataset SHA-256"):
        review_training_plan(plan_for(tmp_path, path, testing_datasets=[
            {"session_id": "test-session", "sha256": sha256_file(path)},
        ]))


def test_rejects_duplicate_training_session_entry(tmp_path, baseline):
    path = baseline()
    with pytest.raises(ValueError, match="Duplicate"):
        review_training_plan(plan_for(tmp_path, path, path))


def test_approved_fit_resets_sma_per_session_and_protects_artifact(tmp_path, baseline, monkeypatch):
    monkeypatch.setattr("src.offline_training.git_metadata", lambda: ("a" * 40, True))
    first = baseline("one", rows=7)
    second = baseline("two", rows=8, offset=60)
    plan = plan_for(tmp_path, first, second)
    path = tmp_path / "training-fixture.joblib"
    trained = train_from_plan(plan, path, model_id="fixture-model", approved=True)
    record = trained.artifact_manifest
    assert [dataset["feature_ready_count"] for dataset in record["training_datasets"]] == [2, 3]
    assert record["training_sample_count"] == int(trained.scaler.n_samples_seen_) == 5
    assert record["feature_names"] == ["co_ma", "co2_ma"]
    assert record["git_dirty"] is True
    assert record["model_sha256"] == sha256_file(path)
    saved = path.read_bytes(), manifest_path(path).read_bytes()
    with pytest.raises(FileExistsError):
        train_from_plan(plan, path, model_id="fixture-model", approved=True)
    assert (path.read_bytes(), manifest_path(path).read_bytes()) == saved
    assert IsolationForestDetector.load(path).artifact_manifest == record
