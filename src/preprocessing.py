"""Data validation and sliding-window moving averages."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import isfinite

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import SensorReading
from .validation import STCC4_ACCEPTED_STATUSES


CO_FRAME_POLICY_ID = "sensor-co-fresh-reused-v1"


def model_input_exclusion(reading: SensorReading, config: PipelineConfig = DEFAULT_CONFIG) -> str | None:
    """Admit a valid pair for this cycle, preserving the CO frame's provenance."""
    if (
        reading.source != "SENSOR"
        or not reading.valid
        or reading.co_valid is not True
        or reading.co2_valid is not True
        or reading.error or reading.co_error or reading.co2_error
    ):
        return "INVALID_SENSOR_SAMPLE"
    if reading.co2_status not in STCC4_ACCEPTED_STATUSES:
        return "INVALID_STCC4_STATUS"
    if any(value is None or not isfinite(value) or value < 0 for value in (reading.co_ppm, reading.co2_ppm)):
        return "INVALID_CONCENTRATION"
    if any(value is not None and not isfinite(value) for value in (reading.temperature_c, reading.humidity_rh)):
        return "INVALID_SENSOR_SAMPLE"
    if reading.co_is_expired is True or reading.co_frame_state == "EXPIRED":
        return "CO_FRAME_EXPIRED"
    if (
        reading.co_is_expired is not False
        or reading.co_frame_state not in ("FRESH", "REUSED")
        or reading.co_is_fresh is not (reading.co_frame_state == "FRESH")
    ):
        return "INELIGIBLE_CO_FRAME"
    age = reading.co_age_seconds
    if age is None or not isfinite(age) or not 0 <= age <= config.ze07_freshness_timeout_seconds:
        return "INVALID_CO_FRAME_AGE"
    return None


def moving_average(values: Sequence[float], window_size: int) -> list[float | None]:
    """Return an aligned sliding-window average; incomplete windows are ``None``."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    if any(not np.isfinite(value) for value in values):
        raise ValueError("values must contain only finite numbers")

    result: list[float | None] = [None] * len(values)
    for index in range(window_size - 1, len(values)):
        result[index] = float(np.mean(values[index - window_size + 1 : index + 1]))
    return result


def preprocess_samples(
    samples: Iterable[SensorReading], window_size: int = DEFAULT_CONFIG.moving_average_window
) -> pd.DataFrame:
    """Validate samples and append aligned CO/CO2 moving-average columns."""
    records = ((sample.timestamp, sample.co_ppm, sample.co2_ppm) for sample in samples)
    frame = pd.DataFrame(records, columns=["timestamp", "co_ppm", "co2_ppm"])
    if frame.empty:
        frame["co_ma"] = pd.Series(dtype="float64")
        frame["co2_ma"] = pd.Series(dtype="float64")
        frame["window_ready"] = pd.Series(dtype="bool")
        return frame

    if frame[["co_ppm", "co2_ppm"]].isna().any().any():
        raise ValueError("gas concentrations cannot be missing")
    if (frame[["co_ppm", "co2_ppm"]] < 0).any().any():
        raise ValueError("gas concentrations cannot be negative")

    frame["co_ma"] = moving_average(frame["co_ppm"].tolist(), window_size)
    frame["co2_ma"] = moving_average(frame["co2_ppm"].tolist(), window_size)
    frame["window_ready"] = frame["co_ma"].notna() & frame["co2_ma"].notna()
    return frame
