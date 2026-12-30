"""Measurement fixtures for isolated software tests."""

from datetime import datetime, timedelta, timezone
from math import cos, sin

from src.anomaly_detector import IsolationForestDetector
from src.feature_extraction import extract_features
from src.models import SensorReading
from src.preprocessing import preprocess_samples


def fitted_detector():
    origin = datetime(2025, 1, 1, tzinfo=timezone.utc)
    readings = [
        SensorReading(origin + timedelta(seconds=i), i, 8 + 0.25 * sin(i / 3), 450 + 3 * cos(i / 5))
        for i in range(101)
    ]
    return IsolationForestDetector().fit(extract_features(preprocess_samples(readings)))
