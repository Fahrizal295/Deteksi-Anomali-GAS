"""Shared valid-reading -> preprocessing -> inference pipeline."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

from .anomaly_detector import IsolationForestDetector
from .config import DEFAULT_CONFIG, PipelineConfig
from .feature_extraction import build_session_features
from .models import SensorReading
from .preprocessing import model_input_exclusion
from .validation import validate_reading
from .warning_manager import WarningManager, WarningStatus


class SensorPipeline:
    """Stateful causal pipeline; invalid readings never enter the SMA/model."""

    def __init__(
        self,
        detector: IsolationForestDetector | None,
        config: PipelineConfig = DEFAULT_CONFIG,
        model_status: str | None = None,
        *,
        instrument: bool = False,
    ):
        self.detector = detector
        self.config = config
        self.model_status = model_status or ("READY" if detector is not None else "MODEL_UNAVAILABLE")
        self.instrument = instrument
        self.warning_manager = WarningManager(config)
        self.valid_samples: list[SensorReading] = []
        self.rows: list[dict[str, object]] = []

    def reset(self) -> None:
        self.valid_samples.clear()
        self.rows.clear()

    def process(self, reading: SensorReading) -> dict[str, object]:
        if reading.source != "SENSOR":
            raise ValueError("SensorPipeline requires source SENSOR")
        total_start_ns = time.perf_counter_ns() if self.instrument else None
        measurements: dict[str, object] | None = None
        if total_start_ns is not None:
            measurements = {
                "preprocessing_ms": None,
                "inference_ms": None,
                "status_ms": None,
                "inference_ready_rows": 0,
                "if_prediction": None,
            }

        checked = validate_reading(reading)
        row = checked.as_dict()
        row.update(
            {"co_ma": None, "co2_ma": None, "feature_ready": False,
             "rate_co": None, "rate_co2": None, "anomaly_score": None, "is_anomaly": None,
             "if_status": "SENSOR ERROR" if not checked.valid else "NOT READY",
             "model_status": self.model_status,
             "safety_status": WarningStatus.SENSOR_ERROR.value if not checked.valid else WarningStatus.NORMAL.value,
             # Backward-compatible alias used by the earlier evaluation code.
             "status": WarningStatus.SENSOR_ERROR.value if not checked.valid else WarningStatus.NORMAL.value}
        )
        if not checked.valid:
            row["error"] = checked.error
        elif model_input_exclusion(checked, self.config) is not None:
            if self.detector is None:
                row["if_status"] = self.model_status
            self._evaluate_status(checked, row, measurements)
        else:
            self._process_valid(checked, row, measurements)

        if measurements is not None:
            # Valid rows capture the decision immediately after evaluating status.
            if not checked.valid:
                measurements["decision_monotonic_ns"] = time.perf_counter_ns()
                measurements["decision_timestamp"] = datetime.now(timezone.utc)
            row.update(measurements)
            row["history_size"] = len(self.valid_samples)
        self.rows.append(row)
        if total_start_ns is not None:
            row["processing_total_ms"] = (time.perf_counter_ns() - total_start_ns) / 1_000_000
        return row

    def _process_valid(
        self,
        checked: SensorReading,
        row: dict[str, object],
        measurements: dict[str, object] | None,
    ) -> None:
        preprocessing_start_ns = time.perf_counter_ns() if measurements is not None else 0
        self.valid_samples.append(checked)
        features = build_session_features(self.valid_samples, self.config)
        if measurements is not None:
            measurements["preprocessing_ms"] = (
                time.perf_counter_ns() - preprocessing_start_ns
            ) / 1_000_000
        if self.detector is None:
            latest = features.iloc[-1]
            is_anomaly = False
            if_status = self.model_status
            anomaly_score = None
        else:
            inference_start_ns = None
            if measurements is not None and isinstance(self.detector, IsolationForestDetector):
                ready_rows = int(features["feature_ready"].sum())
                measurements["inference_ready_rows"] = ready_rows
                if ready_rows:
                    inference_start_ns = time.perf_counter_ns()
            scored = self.detector.predict(features)
            if measurements is not None and inference_start_ns is not None:
                measurements["inference_ms"] = (
                    time.perf_counter_ns() - inference_start_ns
                ) / 1_000_000
            latest = scored.iloc[-1]
            is_anomaly = bool(latest["is_anomaly"])
            if_status = "ANOMALY" if is_anomaly else (
                "NORMAL" if bool(latest["feature_ready"]) else "NOT READY"
            )
            anomaly_score = latest["anomaly_score"]
            if measurements is not None and inference_start_ns is not None and bool(latest["feature_ready"]):
                # Reuse the class already returned as the detector's boolean.
                measurements["if_prediction"] = -1 if is_anomaly else 1

        self._evaluate_status(checked, row, measurements, is_anomaly=is_anomaly, features=latest)
        row.update(
            {"co_ma": latest["co_ma"], "co2_ma": latest["co2_ma"],
             "feature_ready": bool(latest["feature_ready"]),
             "rate_co": latest.get("rate_co"), "rate_co2": latest.get("rate_co2"),
             "anomaly_score": anomaly_score, "is_anomaly": (is_anomaly if self.detector is not None else None),
             "if_status": if_status, "error": None}
        )

    def _evaluate_status(
        self, checked: SensorReading, row: dict[str, object], measurements: dict[str, object] | None,
        *, is_anomaly: bool = False, features: pd.Series | None = None,
    ) -> None:
        status_start_ns = time.perf_counter_ns() if measurements is not None else 0
        rising = features is not None and bool(features.get("rate_co", 0) > 0 or features.get("rate_co2", 0) > 0)
        status = self.warning_manager.evaluate(checked.co_ppm, checked.co2_ppm, is_anomaly=is_anomaly, rising=rising)
        if measurements is not None:
            decision_ns = time.perf_counter_ns()
            measurements["decision_timestamp"] = datetime.now(timezone.utc)
            measurements["decision_monotonic_ns"] = decision_ns
            measurements["status_ms"] = (decision_ns - status_start_ns) / 1_000_000
        row.update(safety_status=status.value, status=status.value)

    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)
