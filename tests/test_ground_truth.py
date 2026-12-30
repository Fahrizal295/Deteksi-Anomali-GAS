import csv
import json
from datetime import datetime, timedelta, timezone

import pytest

from src.anomaly_detector import IsolationForestDetector
from src.config import DEFAULT_CONFIG
from src.experiment_logging import TRIAL_INTEGRITY, open_experiment
from src.ground_truth import EVENT_FIELDS, LABEL_FIELDS, label_trial, main


START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def mark_fixture_legacy(trial):
    # Test semantic validation on a legacy artifact with no original trial seal.
    path = trial / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["experiment_schema_version"] = "1.0"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (trial / TRIAL_INTEGRITY).unlink()


def timestamp(index):
    return START + timedelta(seconds=index)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def event(name, start, end, label_source="REFERENCE_EVENT", **changes):
    return {
        "trial_id": "sensor-trial", "event_id": name, "event_start_utc": timestamp(start).isoformat(),
        "event_end_utc": timestamp(end).isoformat(), "affected_gas": "CO2", "label_source": label_source,
        "notes": "Independent observation; reference clock offset verified against acquisition clock",
        **changes,
    }


@pytest.fixture
def sensor_trial(tmp_path):
    def make_trial(events=(), *, statuses=None, model_status="READY"):
        trial = tmp_path / "sensor-trial"
        detector = IsolationForestDetector() if model_status == "READY" else None
        with open_experiment(
            trial_id=trial.name, scenario_id="S1", source="SENSOR", config=DEFAULT_CONFIG,
            model_status=model_status, model_path=tmp_path / "model.joblib", detector=detector, root=tmp_path,
        ) as logger:
            for index, changes in enumerate(statuses if statuses is not None else [{} for _ in range(6)]):
                logger.write_sample({
                    "source": "SENSOR", "timestamp": timestamp(index), "valid": True,
                    "feature_ready": True, "model_status": model_status,
                    "preprocessing_ms": 1, "inference_ms": 2, "status_ms": 1, "processing_total_ms": 4,
                    "inference_ready_rows": index + 1, "history_size": index + 1, "if_prediction": -1,
                    "decision_timestamp": timestamp(index + 20), "decision_monotonic_ns": index,
                    **changes,
                })
        write_csv(trial / "trial_events.csv", EVENT_FIELDS, events)
        return trial
    return make_trial


def test_verified_sensor_intervals_use_measurement_timestamp_and_exclusive_end(sensor_trial):
    trial = sensor_trial([
        event("baseline", 0, 2, "MANUAL_NORMAL"),
        event("increase", 2, 4, reference_crossing_utc=timestamp(3).isoformat()),
        event("unknown-interval", 4, 5, "REFERENCE_AMBIGUOUS"),
    ])
    original = (trial / "samples.csv").read_bytes()
    fields, rows = read_csv(label_trial(trial))
    assert fields[-5:] == list(LABEL_FIELDS)
    assert [row["ground_truth"] for row in rows] == ["0", "0", "1", "1", "", ""]
    assert [row["event_id"] for row in rows] == [
        "baseline", "baseline", "increase", "increase", "unknown-interval", "",
    ]
    assert [row["evaluation_eligible"] for row in rows] == ["True"] * 4 + ["False"] * 2
    assert rows[-1]["exclusion_reason"] == "AMBIGUOUS_OR_UNLABELED"
    assert (trial / "samples.csv").read_bytes() == original
    with pytest.raises(FileExistsError):
        label_trial(trial)
    assert (trial / "samples.csv").read_bytes() == original


def test_sensor_s1_requires_explicit_normal_reference(sensor_trial):
    trial = sensor_trial()
    _, rows = read_csv(label_trial(trial))
    assert all(row["ground_truth"] == "" for row in rows)
    assert all(row["evaluation_eligible"] == "False" for row in rows)


@pytest.mark.parametrize(("statuses", "model_status", "reasons"), [
    (
        [{"valid": False}, {"feature_ready": False}, {"if_prediction": "0"}, {"if_prediction": 1}],
        "READY", ["INVALID_SAMPLE", "WARM_UP", "INVALID_IF_PREDICTION", ""],
    ),
    ([{}], "MODEL_UNAVAILABLE", ["MODEL_UNAVAILABLE"]),
])
def test_eligibility_excludes_invalid_warmup_and_non_if_models(sensor_trial, statuses, model_status, reasons):
    trial = sensor_trial([event("normal", 0, 8, "MANUAL_NORMAL")], statuses=statuses, model_status=model_status)
    _, rows = read_csv(label_trial(trial))
    assert [row["exclusion_reason"] for row in rows] == reasons
    assert [row["evaluation_eligible"] for row in rows] == [str(not reason) for reason in reasons]


@pytest.mark.parametrize(("events", "message"), [
    ([event("one", 0, 3), event("two", 2, 4)], "Overlapping"),
    ([event("one", 0, 2), event("one", 2, 4)], "duplicate event_id"),
    ([event("empty", 2, 2)], "empty or reversed"),
    ([event("bad", 0, 4, event_start_utc="2025-01-01T00:00:00")], "explicit offset"),
    ([event("bad", 0, 4, reference_crossing_utc=timestamp(4).isoformat())], "within an anomaly event"),
    ([event("bad", 0, 4, start_sample_index=0)], "measurement timestamps"),
    ([event("bad", 0, 4, notes="")], "require notes"),
    ([event("bad", 0, 4, "DUMMY_PROTOCOL_EVENT")], "Unsupported independent label_source"),
    ([event("bad", 0, 4, "if_prediction")], "Unsupported independent label_source"),
    ([event("bad", 0, 4, "threshold")], "Unsupported independent label_source"),
])
def test_rejects_invalid_or_nonindependent_events(sensor_trial, events, message):
    trial = sensor_trial(events)
    original = (trial / "samples.csv").read_bytes()
    with pytest.raises(ValueError, match=message):
        label_trial(trial)
    assert not (trial / "labeled_samples.csv").exists()
    assert (trial / "samples.csv").read_bytes() == original


@pytest.mark.parametrize(("changes", "message"), [
    ({"sample_index": "-1"}, "nonnegative integer"),
    ({"sample_index": "3"}, "contiguous"),
    ({"timestamp": "invalid"}, "measurement timestamp"),
    ({"timestamp": timestamp(0).isoformat()}, "strictly increasing"),
    ({"source": "DUMMY"}, "identity or source"),
])
def test_rejects_invalid_sample_keys_or_measurement_times(sensor_trial, changes, message):
    trial = sensor_trial()
    mark_fixture_legacy(trial)
    path = trial / "samples.csv"
    fields, rows = read_csv(path)
    rows[1].update(changes)
    write_csv(path, fields, rows)
    with pytest.raises(ValueError, match=message):
        label_trial(trial)


def test_non_sensor_manifest_is_rejected_before_labeling(sensor_trial):
    trial = sensor_trial()
    path = trial / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "source": "DUMMY"}), encoding="utf-8")
    with pytest.raises(ValueError, match="source SENSOR"):
        label_trial(trial)
    assert not (trial / "labeled_samples.csv").exists()


def test_labeler_rejects_trial_times_overlapping_training(sensor_trial):
    trial = sensor_trial()
    mark_fixture_legacy(trial)
    path = trial / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "training_datasets": [{
        "session_id": "training-1", "first_timestamp_utc": timestamp(2).isoformat(),
        "last_timestamp_utc": timestamp(3).isoformat(),
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="measurements overlap"):
        label_trial(trial)
    assert not (trial / "labeled_samples.csv").exists()


def test_cli_labels_trial(sensor_trial, monkeypatch, capsys):
    trial = sensor_trial([event("normal", 0, 6, "MANUAL_NORMAL")])
    monkeypatch.setattr("sys.argv", ["ground_truth", "label", str(trial)])
    main()
    assert "labeled_samples.csv" in capsys.readouterr().out
    _, rows = read_csv(trial / "labeled_samples.csv")
    assert {row["ground_truth"] for row in rows} == {"0"}


def test_cli_initializes_sensor_template_without_claiming_a_label(sensor_trial, monkeypatch):
    trial = sensor_trial()
    events = trial / "trial_events.csv"
    events.unlink()
    monkeypatch.setattr("sys.argv", ["ground_truth", "init-events", str(trial)])
    main()
    assert read_csv(events) == (list(EVENT_FIELDS), [])
    assert all(row["ground_truth"] == "" for row in read_csv(label_trial(trial))[1])


@pytest.mark.parametrize(("manifest_changes", "message"), [
    ({"trial_status": "RUNNING"}, "Finish the trial"),
    ({"sample_count": 7}, "row count"),
])
def test_rejects_running_or_inconsistent_trial(sensor_trial, manifest_changes, message):
    trial = sensor_trial()
    mark_fixture_legacy(trial)
    path = trial / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**manifest, **manifest_changes}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        label_trial(trial)
    assert not (trial / "labeled_samples.csv").exists()
