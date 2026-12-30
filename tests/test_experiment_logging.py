import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.acquisition_service import LIVE_FIELDS, main, run
from src.anomaly_detector import IsolationForestDetector
from src.config import DEFAULT_CONFIG
from src.experiment_logging import open_experiment
from src.models import SensorReading
from src.sensor_pipeline import SensorPipeline
from src.sensors.ze07_co import ZE07Snapshot


def load_manifest(trial_dir):
    return json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))


def read_samples(trial_dir):
    with (trial_dir / "samples.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


@pytest.fixture
def options(tmp_path):
    return {
        "root": tmp_path / "experiments",
        "trial_id": "S1_trial-01",
        "scenario_id": "S1",
        "source": "SENSOR",
        "config": DEFAULT_CONFIG,
        "model_status": "MODEL_UNAVAILABLE",
        "model_path": tmp_path / "missing.joblib",
    }


def test_trial_schema_and_manifest(options):
    model_bytes = b"fixture for the read-only hash"
    options["model_path"].write_bytes(model_bytes)
    detector = IsolationForestDetector()
    detector.model.set_params(n_estimators=17, max_samples=30)
    options.update(detector=detector, model_status="READY")
    trial_dir = options["root"] / options["trial_id"]
    reading = SensorReading(
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        monotonic_time=0.0,
        co_ppm=None,
        co2_ppm=450,
        source="SENSOR",
        valid=False,
    )
    row = SensorPipeline(None, model_status="READY", instrument=True).process(reading)

    with open_experiment(**options) as logger:
        running = load_manifest(trial_dir)
        assert running["trial_status"] == "RUNNING"
        assert running["end_timestamp_utc"] is None
        logger.write_sample({**row, "sample_index": 99, "ground_truth": True})
        logger.write_sample(row)
        assert len(read_samples(trial_dir)[1]) == 2

    fields, rows = read_samples(trial_dir)
    assert len(LIVE_FIELDS) == 39
    assert fields == list(LIVE_FIELDS) + [
        "scenario_id", "trial_id", "sample_index", "preprocessing_ms", "inference_ms",
        "status_ms", "processing_total_ms", "inference_ready_rows", "history_size",
        "if_prediction", "decision_timestamp", "decision_monotonic_ns",
    ]
    assert [row["sample_index"] for row in rows] == ["0", "1"]
    assert rows[0]["trial_id"] == options["trial_id"]
    assert rows[0]["scenario_id"] == "S1"
    assert rows[0]["co_ppm"] == ""
    assert rows[0]["preprocessing_ms"] == ""
    assert rows[0]["if_prediction"] == ""
    assert rows[0]["decision_timestamp"].endswith("+00:00")
    assert float(rows[0]["processing_total_ms"]) >= 0

    manifest = load_manifest(trial_dir)
    assert manifest["experiment_schema_version"] == "1.2"
    assert manifest["trial_id"] == options["trial_id"]
    assert manifest["scenario_id"] == "S1"
    assert manifest["source"] == "SENSOR"
    assert manifest["trial_status"] == "COMPLETED"
    assert manifest["sample_count"] == 2
    assert manifest["start_timestamp_utc"] == running["start_timestamp_utc"]
    start = datetime.fromisoformat(manifest["start_timestamp_utc"])
    end = datetime.fromisoformat(manifest["end_timestamp_utc"])
    assert start.tzinfo is timezone.utc and end.tzinfo is timezone.utc
    assert start <= end
    assert manifest["sampling_interval_seconds"] == 1
    assert manifest["moving_average_window"] == 5
    assert manifest["co_threshold_ppm"] == 35.0
    assert manifest["co2_threshold_ppm"] == 1000.0
    assert manifest["model_status"] == "READY"
    assert manifest["model_filename"] == options["model_path"].name
    assert manifest["model_sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert manifest["model_feature_names"] == ["co_ma", "co2_ma"]
    assert manifest["isolation_forest_config"] == detector.model.get_params(deep=False)
    assert manifest["python_version"] == platform.python_version()
    assert manifest["scikit_learn_version"] == version("scikit-learn")
    assert manifest["numpy_version"] == version("numpy")
    assert manifest["pandas_version"] == version("pandas")
    assert manifest["os"] and manifest["hardware_platform"]
    assert "git_commit" in manifest and "git_dirty" in manifest
    assert manifest["model_type"] == "IsolationForest"
    assert manifest["valid_sample_count"] == 0
    assert manifest["invalid_sample_count"] == 2
    assert sorted(path.name for path in trial_dir.iterdir()) == [
        "cycle_timing.csv", "manifest.json", "samples.csv", "trial.integrity.json",
    ]


@pytest.mark.parametrize("trial_id", ["", ".", "..", "../outside", r"..\outside", "/outside",
                                      r"C:\outside", "a:b", "CON", "lpt1", "trial ", "a" * 65])
def test_rejects_unsafe_trial_id_before_creating_any_directory(options, trial_id):
    options["trial_id"] = trial_id
    with pytest.raises(ValueError, match="trial_id"), open_experiment(**options):
        pytest.fail("Unsafe trial ID was accepted")
    assert not options["root"].exists()


def test_duplicate_is_rejected_while_trial_is_open_and_after_completion(options):
    trial_dir = options["root"] / options["trial_id"]
    with open_experiment(**options):
        with pytest.raises(FileExistsError, match="already exists"), open_experiment(**options):
            pytest.fail("Active trial was overwritten")
    before = {path.name: path.read_bytes() for path in trial_dir.iterdir()}
    with pytest.raises(FileExistsError, match="already exists"), open_experiment(**options):
        pytest.fail("Completed trial was overwritten")
    assert {path.name: path.read_bytes() for path in trial_dir.iterdir()} == before


@pytest.mark.parametrize(("error", "status"), [
    (KeyboardInterrupt, "INTERRUPTED"),
    (RuntimeError, "FAILED"),
])
def test_partial_trial_keeps_written_rows(options, error, status):
    trial_dir = options["root"] / options["trial_id"]
    reading = SensorReading(datetime.now(timezone.utc), 0, 8, 450, source="SENSOR")
    with pytest.raises(error), open_experiment(**options) as logger:
        logger.write_sample(SensorPipeline(None, instrument=True).process(reading))
        raise error()
    manifest = load_manifest(trial_dir)
    assert manifest["trial_status"] == status
    assert manifest["end_timestamp_utc"] is not None
    assert manifest["sample_count"] == len(read_samples(trial_dir)[1]) == 1


def test_uninstrumented_or_wrong_source_rows_are_rejected(options):
    with open_experiment(**options) as logger:
        with pytest.raises(ValueError, match="source"):
            logger.write_sample({"source": "NON_SENSOR"})
        with pytest.raises(ValueError, match="instrumented"):
            logger.write_sample({"source": "SENSOR"})
        assert logger.sample_count == 0


def test_experiment_cli_records_physical_scenario_and_leaves_live_feed_untouched(tmp_path, monkeypatch):
    live = tmp_path / "live.csv"
    control = tmp_path / "control.json"
    live.write_bytes(b"existing feed")
    control.write_text('{"command":"pause"}', encoding="utf-8")
    root = tmp_path / "experiments"
    monkeypatch.setattr("src.acquisition_service.os", SimpleNamespace(name="posix"))
    monkeypatch.setattr("src.acquisition_service._sensor_readers", _fake_readers)
    monkeypatch.setattr("sys.argv", [
        "acquisition_service", "--mode", "sensor", "--scenario-id", "S2", "--trial-id", "s2-run",
        "--max-samples", "2", "--output", str(live), "--control", str(control),
        "--lock", str(tmp_path / "acquisition.lock"), "--model", str(tmp_path / "absent.joblib"),
        "--experiments-dir", str(root),
    ])
    main()
    assert live.read_bytes() == b"existing feed"
    assert control.read_text(encoding="utf-8") == '{"command":"pause"}'
    manifest = load_manifest(root / "s2-run")
    assert manifest["trial_status"] == "COMPLETED"
    assert manifest["model_status"] == "MODEL_UNAVAILABLE"
    assert manifest["model_sha256"] is None
    assert manifest["model_feature_names"] is None
    assert manifest["isolation_forest_config"] is None
    _, rows = read_samples(root / "s2-run")
    assert [(row["source"], row["scenario_id"], row["sample_index"]) for row in rows] == [
        ("SENSOR", "S2", "0"), ("SENSOR", "S2", "1"),
    ]
    assert manifest["valid_sample_count"] == 2 and manifest["invalid_sample_count"] == 0
    assert (root / "s2-run" / "trial_events.csv").is_file()
    assert rows[0]["preprocessing_ms"] != ""


def test_default_run_only_writes_live_csv(tmp_path):
    live = tmp_path / "live.csv"
    experiments = tmp_path / "experiments"
    run(
        live, tmp_path / "absent.joblib", tmp_path / "control.json",
        max_samples=1, lock_path=tmp_path / "acquisition.lock", sleep_fn=lambda _: None,
        experiments_dir=experiments, sensor_readers_factory=_fake_readers, platform_name="posix",
    )
    with live.open(newline="", encoding="utf-8") as stream:
        assert next(csv.reader(stream)) == list(LIVE_FIELDS)
    assert not experiments.exists()


def _fake_readers():
    timestamp = datetime.now(timezone.utc)
    co_reading = SensorReading(timestamp, 0, 8, None)
    frame_ids = iter(range(1, 100))
    co = SimpleNamespace(
        start=Mock(), stop=Mock(),
        snapshot=lambda: ZE07Snapshot(co_reading, next(frame_ids), 0.2, True, False, "FRESH"),
    )
    co2 = SimpleNamespace(
        open=Mock(), close=Mock(),
        read=lambda: SensorReading(timestamp, 0, None, 450, co2_status=0),
    )
    return co, co2


def test_sensor_trial_uses_hardware_source_and_closes_readers(tmp_path):
    co, co2 = _fake_readers()
    live = tmp_path / "live.csv"
    experiments = tmp_path / "experiments"
    run(
        live, tmp_path / "absent.joblib", tmp_path / "control.json",
        max_samples=1, lock_path=tmp_path / "acquisition.lock",
        sensor_readers_factory=lambda: (co, co2), platform_name="posix",
        trial_id="sensor-001", scenario_id="S1", experiments_dir=experiments,
    )
    co.start.assert_called_once()
    co.stop.assert_called_once()
    co2.open.assert_called_once()
    co2.close.assert_called_once()
    assert not live.exists()
    trial_dir = experiments / "sensor-001"
    assert load_manifest(trial_dir)["source"] == "SENSOR"
    _, rows = read_samples(trial_dir)
    assert rows[0]["source"] == "SENSOR"
    assert rows[0]["co_ppm"] == "8"
    assert rows[0]["co2_ppm"] == "450"
    assert rows[0]["cycle_end_monotonic"] != ""
