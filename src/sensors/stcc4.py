"""DFRobot STCC4 SEN0678 adapter for Raspberry Pi I2C bus 1/address 0x64."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from ..models import SensorReading
from ..validation import validate_stcc4_status
from .stcc4_protocol import STCC4ReadError


class STCC4Reader:
    """Thin adapter around the vendored official DFRobot Python driver."""

    DEFAULT_ADDRESS = 0x64

    def __init__(
        self,
        address: int = DEFAULT_ADDRESS,
        driver: Any | None = None,
        read_attempts: int = 2,
        retry_delay_seconds: float = 0.15,
    ) -> None:
        self.address = address
        if read_attempts < 1:
            raise ValueError("read_attempts must be positive")
        self.read_attempts = read_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self._driver = driver
        self._started = False
        self.total_read_attempts = 0
        self.measurement_unavailable = 0
        self.measurements_valid = 0
        self.last_error: str | None = None
        self.diagnostic_counts = dict.fromkeys((
            "successful_reads", "data_not_ready", "i2c_transport_errors", "crc_errors",
            "invalid_sensor_status", "retry_attempts", "recovered_cycles", "final_failed_cycles",
            "unknown_errors", "read_nack_or_remote_io", "short_responses",
        ), 0)
        self.last_retry_duration_ms: float | None = None

    @property
    def diagnostics(self) -> dict[str, int | float | str | None]:
        return {
            "read_attempts": self.total_read_attempts,
            "measurement_unavailable": self.measurement_unavailable,
            "measurements_valid": self.measurements_valid,
            "last_error": self.last_error,
            "last_retry_duration_ms": self.last_retry_duration_ms,
            **self.diagnostic_counts,
        }

    def open(self) -> None:
        if self._driver is None:
            from .vendor.DFRobot_STCC4 import DFRobot_STCC4_I2C

            self._driver = DFRobot_STCC4_I2C(self.address)
        if not self._started:
            if not self._driver.start_measurement():
                raise RuntimeError("STCC4 continuous measurement could not start")
            self._started = True

    def close(self) -> None:
        if self._driver is not None and self._started:
            self._driver.stop_measurement()
        self._started = False

    def read(self) -> SensorReading:
        self.open()
        measurement = None
        command_sent = False
        split_read = hasattr(self._driver, "begin_measurement_read")
        retry_started = None
        failure = None
        self.last_retry_duration_ms = None
        for attempt in range(self.read_attempts):
            self.total_read_attempts += 1
            if attempt:
                self.diagnostic_counts["retry_attempts"] += 1
            try:
                if split_read:
                    if not command_sent:
                        self._driver.begin_measurement_read()
                        command_sent = True
                    measurement = self._driver.read_measurement_response()
                else:
                    measurement = self._driver.measurement()
            except STCC4ReadError as exc:
                category = exc.category if exc.category in self.diagnostic_counts else "unknown_errors"
                self.diagnostic_counts[category] += 1
                if category in ("read_nack_or_remote_io", "short_responses"):
                    self.diagnostic_counts["unknown_errors"] += 1
                failure = str(exc)
            if measurement is not None:
                break
            if not split_read:
                self.diagnostic_counts["unknown_errors"] += 1
            self.measurement_unavailable += 1
            if attempt + 1 < self.read_attempts:
                if retry_started is None:
                    retry_started = time.monotonic()
                time.sleep(self.retry_delay_seconds)
        if retry_started is not None:
            self.last_retry_duration_ms = (time.monotonic() - retry_started) * 1000
        if measurement is None:
            self.diagnostic_counts["final_failed_cycles"] += 1
            self.last_error = "STCC4 measurement not available after retries"
            if failure:
                self.last_error += f": {failure}"
            raise TimeoutError(self.last_error)
        co2_ppm, temperature_c, humidity_rh, status = measurement
        valid, error = validate_stcc4_status(int(status))
        self.diagnostic_counts["successful_reads"] += 1
        if not valid:
            self.diagnostic_counts["invalid_sensor_status"] += 1
            self.diagnostic_counts["final_failed_cycles"] += 1
        elif retry_started is not None:
            self.diagnostic_counts["recovered_cycles"] += 1
        self.measurements_valid += 1
        self.last_error = error
        return SensorReading(
            timestamp=datetime.now(timezone.utc),
            monotonic_time=time.monotonic(),
            co_ppm=None,
            co2_ppm=float(co2_ppm),
            temperature_c=float(temperature_c),
            humidity_rh=float(humidity_rh),
            co2_status=int(status),
            source="SENSOR",
            valid=valid,
            error=error,
        )
