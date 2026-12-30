"""Central configuration for the gas anomaly detection pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """Parameters shared by the sensor acquisition and processing pipeline."""

    co_threshold_ppm: float = 35.0
    co2_threshold_ppm: float = 1000.0
    sampling_interval_seconds: int = 1
    ze07_freshness_timeout_seconds: float = 1.5
    moving_average_window: int = 5
    isolation_forest_estimators: int = 100
    isolation_forest_contamination: float = 0.03
    isolation_forest_random_state: int = 42


DEFAULT_CONFIG = PipelineConfig()
