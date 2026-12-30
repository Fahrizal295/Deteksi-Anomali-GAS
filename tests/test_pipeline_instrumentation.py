import csv
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src import sensor_pipeline
from src.acquisition_service import _write_row
from src.anomaly_detector import IsolationForestDetector
from src.models import SensorReading
from src.sensor_pipeline import SensorPipeline


MEASUREMENT_FIELDS = {
    "preprocessing_ms", "inference_ms", "status_ms", "processing_total_ms",
    "inference_ready_rows", "history_size", "if_prediction",
    "decision_timestamp", "decision_monotonic_ns",
}
LIVE_HEADER = (
    "timestamp,monotonic_time,co_ppm,co2_ppm,temperature_c,humidity_rh,co2_status,"
    "source,valid,error,sample_id,co_valid,co_error,co2_valid,co2_error,co_timestamp,"
    "co2_timestamp,cycle_start_timestamp,cycle_end_timestamp,cycle_start_monotonic,"
    "cycle_end_monotonic,co_diagnostics,co2_diagnostics,co_frame_id,co_age_seconds,"
    "co_is_fresh,co_is_expired,co_frame_state,co_ma,co2_ma,feature_ready,rate_co,"
    "rate_co2,anomaly_score,is_anomaly,if_status,model_status,safety_status,status"
).split(",")


def reading(index, *, co=8.0, valid=True):
    return SensorReading(
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index),
        monotonic_time=float(index),
        co_ppm=co if valid else None,
        co2_ppm=450.0,
        co2_status=0,
        valid=valid,
        co_valid=valid, co2_valid=valid, co_frame_id=index + 1, co_age_seconds=0.2,
        co_is_fresh=True, co_is_expired=False, co_frame_state="FRESH",
    )


@pytest.fixture
def detector():
    # Exercise the real wrapper and feature mask without fitting or loading a model.
    detector = IsolationForestDetector()
    detector.is_fitted = True
    detector.scaler.n_features_in_ = 2
    detector.scaler.transform = Mock(side_effect=lambda matrix: matrix)
    detector.model.n_features_in_ = 2
    detector.model.decision_function = Mock(side_effect=lambda matrix: 10 - matrix[:, 0])
    detector.model.predict = Mock(side_effect=lambda matrix: np.where(matrix[:, 0] > 10, -1, 1))
    return detector


def test_default_and_explicit_disable_skip_clock_and_keep_row_schema(monkeypatch):
    clock = Mock()
    monkeypatch.setattr(sensor_pipeline, "time", SimpleNamespace(perf_counter_ns=clock))
    for pipeline in (SensorPipeline(None), SensorPipeline(None, instrument=False)):
        assert MEASUREMENT_FIELDS.isdisjoint(pipeline.process(reading(0)))
    clock.assert_not_called()


def test_total_times_validation_processing_and_row_storage(monkeypatch, detector):
    pipeline = SensorPipeline(detector, instrument=True)
    for index in range(5):
        pipeline.process(reading(index))

    elapsed_ns = 0

    def clock():
        return elapsed_ns

    def timed(operation, milliseconds):
        def call(*args, **kwargs):
            nonlocal elapsed_ns
            elapsed_ns += milliseconds * 1_000_000
            return operation(*args, **kwargs)
        return call

    class TimedRows(list):
        def append(self, row):
            # Work after the local decision belongs to total processing time.
            timed(super().append, 11)(row)

    pipeline.rows = TimedRows(pipeline.rows)
    monkeypatch.setattr(sensor_pipeline, "time", SimpleNamespace(perf_counter_ns=clock))
    monkeypatch.setattr(sensor_pipeline, "validate_reading", timed(sensor_pipeline.validate_reading, 7))
    monkeypatch.setattr(sensor_pipeline, "build_session_features", timed(sensor_pipeline.build_session_features, 5))
    monkeypatch.setattr(detector, "predict", timed(detector.predict, 13))
    monkeypatch.setattr(pipeline.warning_manager, "evaluate", timed(pipeline.warning_manager.evaluate, 4))

    row = pipeline.process(reading(5))

    assert row["preprocessing_ms"] == 5.0
    assert row["inference_ms"] == 13.0
    assert row["status_ms"] == 4.0
    assert row["processing_total_ms"] == 40.0
    assert row["decision_monotonic_ns"] == 29_000_000
    assert row["decision_timestamp"].tzinfo is timezone.utc
    assert pipeline.rows[-1] is row


def test_feature_warmup_and_model_batch_sizes(detector):
    pipeline = SensorPipeline(detector, instrument=True)
    rows = [pipeline.process(reading(index)) for index in range(7)]
    assert [row["history_size"] for row in rows] == list(range(1, 8))
    assert [row["inference_ready_rows"] for row in rows] == [0, 0, 0, 0, 0, 1, 2]
    for row in rows[:5]:
        assert row["if_status"] == "NOT READY"
        assert row["is_anomaly"] is False
        assert row["if_prediction"] is None
        assert row["inference_ms"] is None
    for row in rows[5:]:
        assert row["if_prediction"] == 1
        assert row["inference_ms"] >= 0
    for row in rows:
        assert MEASUREMENT_FIELDS <= row.keys()
        assert row["preprocessing_ms"] >= 0
        assert row["status_ms"] >= 0
        assert row["processing_total_ms"] >= 0
    assert [len(call.args[0]) for call in detector.model.predict.call_args_list] == [1, 2]
    assert detector.model.decision_function.call_count == 2
    assert detector.scaler.transform.call_count == 2
    pipeline.reset()
    assert pipeline.process(reading(0))["history_size"] == 1


def test_unavailable_model_still_times_threshold_evaluation():
    pipeline = SensorPipeline(None, model_status="MODEL_UNAVAILABLE", instrument=True)
    for index in range(5):
        pipeline.process(reading(index))
    row = pipeline.process(reading(5, co=35.0))
    assert row["feature_ready"] is True
    assert row["if_status"] == "MODEL_UNAVAILABLE"
    assert row["safety_status"] == "THRESHOLD ALERT"
    assert row["inference_ready_rows"] == 0
    assert row["inference_ms"] is None
    assert row["if_prediction"] is None
    assert row["status_ms"] >= 0


def test_invalid_row_skips_all_stages_and_preserves_valid_history(detector, monkeypatch):
    pipeline = SensorPipeline(detector, instrument=True)
    for index in range(6):
        pipeline.process(reading(index))
    ticks = iter([0, 2_000_000, 5_000_000])
    monkeypatch.setattr(sensor_pipeline, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    row = pipeline.process(reading(6, valid=False))
    assert row["status"] == "SENSOR ERROR"
    for name in ("preprocessing_ms", "inference_ms", "status_ms", "if_prediction"):
        assert row[name] is None
    assert row["inference_ready_rows"] == 0
    assert row["history_size"] == 6
    assert row["decision_monotonic_ns"] == 2_000_000
    assert row["decision_timestamp"].tzinfo is timezone.utc
    assert row["processing_total_ms"] == 5.0
    assert detector.model.predict.call_count == 1


def test_measurements_leave_detection_and_existing_row_fields_unchanged(detector):
    default = SensorPipeline(detector)
    instrumented = SensorPipeline(detector, instrument=True)
    inputs = [reading(index) for index in range(6)]
    inputs.extend([reading(6, co=30), reading(7, co=35), reading(8, valid=False)])
    rows = [instrumented.process(sample) for sample in inputs]
    pd.testing.assert_frame_equal(
        pd.DataFrame([{key: value for key, value in row.items() if key not in MEASUREMENT_FIELDS}
                      for row in rows]),
        pd.DataFrame([default.process(sample) for sample in inputs]),
    )
    assert rows[5]["if_prediction"] == 1
    assert rows[6]["if_prediction"] == -1
    assert rows[6]["safety_status"] == "EARLY WARNING"
    assert rows[7]["safety_status"] == "THRESHOLD ALERT"


def test_live_csv_header_and_values_stay_compatible(tmp_path):
    output = tmp_path / "live.csv"
    sample = reading(0)
    _write_row(output, SensorPipeline(None).process(sample))
    _write_row(output, SensorPipeline(None, instrument=True).process(sample))
    with output.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == LIVE_HEADER
        original, instrumented = reader
    assert instrumented == original
