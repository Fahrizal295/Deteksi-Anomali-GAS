from datetime import datetime, timedelta, timezone

import pytest

from src.feature_extraction import extract_features
from src.models import SensorReading
from src.preprocessing import preprocess_samples
from src.sensor_pipeline import SensorPipeline
from src.warning_manager import WarningManager, WarningStatus
from tests.sensor_fixtures import fitted_detector


def test_feature_extraction_uses_timestamp_for_causal_rate():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    samples = [SensorReading(start + timedelta(seconds=t), t, co, co * 10) for t, co in ((0, 1), (5, 2), (10, 4))]
    result = extract_features(preprocess_samples(samples, window_size=1))
    assert result.loc[2, "rate_co"] == pytest.approx(0.4)
    assert not result.loc[0, "feature_ready"]


def test_detector_trains_on_normal_and_marks_anomalous_rise():
    pipeline = SensorPipeline(fitted_detector())
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = [
        pipeline.process(SensorReading(start + timedelta(seconds=i), i, 8 if i < 7 else 32,
                                       450 if i < 7 else 950, co2_status=0,
                                       co_valid=True, co2_valid=True, co_frame_id=i + 1, co_age_seconds=0.2,
                                       co_is_fresh=True, co_is_expired=False, co_frame_state="FRESH"))
        for i in range(14)
    ]
    assert any(row["is_anomaly"] for row in rows[7:])
    assert any(row["safety_status"] == "EARLY WARNING" for row in rows[7:])


def test_warning_manager_checks_raw_threshold_before_anomaly_logic():
    manager = WarningManager()
    assert manager.evaluate(36, 500, is_anomaly=False) == WarningStatus.THRESHOLD_ALERT
    assert manager.evaluate(10, 500, is_anomaly=True, rising=True) == WarningStatus.EARLY_WARNING
    assert manager.evaluate(10, 500, is_anomaly=True, rising=False) == WarningStatus.NORMAL


def test_threshold_crossing_and_invalid_data():
    manager = WarningManager()
    assert manager.evaluate(35, 450) == WarningStatus.THRESHOLD_ALERT
    assert manager.evaluate(8, 1000) == WarningStatus.THRESHOLD_ALERT
    assert manager.evaluate(float("nan"), 400) == WarningStatus.SENSOR_ERROR
    assert manager.evaluate(-1, 400) == WarningStatus.SENSOR_ERROR
