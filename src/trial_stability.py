"""Exclusive post-handoff pre-trial checks; these observations never enter the model."""
from __future__ import annotations

import csv
from collections import deque
from pathlib import Path

from .config import DEFAULT_CONFIG
from .models import SensorReading
from .provenance import sha256_file, utc_now, write_new_json
from .validation import validate_reading


STABLE_SAMPLES = 15
MAX_ATTEMPTS = 120
CO_MAX_STEP_PPM = 2.0
CO2_MAX_STEP_PPM = 25.0
CO2_MAX_SPREAD_PPM = 50.0
MAX_INTERVAL_FACTOR = 1.5


class StabilityWindow:
    """Require consecutive valid, under-threshold readings with bounded variability."""

    def __init__(self, config=DEFAULT_CONFIG):
        self.config = config
        self.rows = deque(maxlen=STABLE_SAMPLES)

    def observe(self, reading, cycle_start):
        # The gate does not inspect an IF label or update any inference pipeline.
        checked = validate_reading(reading)
        valid = checked.valid and checked.co_valid is True and checked.co2_valid is True
        if not valid:
            self.rows.clear()
            return checked, "INVALID_SENSOR"
        co, co2 = float(checked.co_ppm), float(checked.co2_ppm)
        if co >= self.config.co_threshold_ppm or co2 >= self.config.co2_threshold_ppm:
            self.rows.clear()
            return checked, "AT_OR_ABOVE_OPERATIONAL_THRESHOLD"
        outcome = "ACCUMULATING"
        if self.rows:
            prev_time, prev_co, prev_co2 = self.rows[-1]
            interval = cycle_start - prev_time
            if not 0.0 < interval <= MAX_INTERVAL_FACTOR * self.config.sampling_interval_seconds:
                outcome = "DISCONTINUITY"
            elif abs(co - prev_co) > CO_MAX_STEP_PPM or abs(co2 - prev_co2) > CO2_MAX_STEP_PPM:
                outcome = "ADJACENT_CHANGE"
            if outcome != "ACCUMULATING":
                self.rows.clear()
        self.rows.append((cycle_start, co, co2))
        co2_values = [sample[2] for sample in self.rows]
        if max(co2_values) - min(co2_values) > CO2_MAX_SPREAD_PPM:
            self.rows.clear()
            self.rows.append((cycle_start, co, co2))
            outcome = "CO2_WINDOW_SPREAD"
        if len(self.rows) == STABLE_SAMPLES:
            outcome = "PASSED"
        return checked, outcome


def stabilize(directory: Path, trial_id, read, *, clock, sleep, config=DEFAULT_CONFIG):
    """Sample the already-open readers, recording a separate sealed audit."""
    directory.mkdir(parents=True, exist_ok=False)
    csv_path = directory / "stabilization_samples.csv"
    manifest_path = directory / "stabilization_manifest.json"
    fields = ("attempt_index", "gate_cycle_start_monotonic", "gate_state", "stable_streak",
              *SensorReading.__dataclass_fields__)
    gate = StabilityWindow(config)
    complete = False
    attempts = 0
    final_state = "NOT_STARTED"
    start_utc = utc_now()
    error_type = None
    try:
        with csv_path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            stream.flush()
            for index in range(MAX_ATTEMPTS):
                cycle_start = clock()
                reading, final_state = gate.observe(read(), cycle_start)
                if reading.source != "SENSOR":
                    raise ValueError("Trial stabilization requires source SENSOR")
                writer.writerow({"attempt_index": index, "gate_cycle_start_monotonic": cycle_start,
                                 "gate_state": final_state, "stable_streak": len(gate.rows), **reading.as_dict()})
                stream.flush()
                attempts += 1
                # Wait one normal interval from this cycle's release. No catch-up bursts in precheck.
                next_release = cycle_start + config.sampling_interval_seconds
                sleep(max(0.0, next_release - clock()))
                if final_state == "PASSED":
                    complete = True
                    break
            if not complete:
                raise RuntimeError("Post-handoff stabilization timed out; no official slots were opened")
    except BaseException as exc:
        error_type = type(exc).__name__
        raise
    finally:
        write_new_json(manifest_path, {
            "schema_version": "1.0", "trial_id": trial_id, "source": "SENSOR",
            "scope": "POST_HANDOFF_PRETRIAL_ONLY", "status": "PASSED" if complete else "FAILED",
            "error_type": error_type, "start_timestamp_utc": start_utc, "end_timestamp_utc": utc_now(),
            "observations": attempts, "last_gate_state": final_state, "stable_streak": len(gate.rows),
            "sampling_interval_seconds": config.sampling_interval_seconds,
            "rules": {"required_consecutive": STABLE_SAMPLES, "max_attempts": MAX_ATTEMPTS,
                      "co_limit_ppm": config.co_threshold_ppm, "co2_limit_ppm": config.co2_threshold_ppm,
                      "co_max_adjacent_change_ppm": CO_MAX_STEP_PPM, "co2_max_adjacent_change_ppm": CO2_MAX_STEP_PPM,
                      "co2_max_window_spread_ppm": CO2_MAX_SPREAD_PPM,
                      "max_interval_s": MAX_INTERVAL_FACTOR * config.sampling_interval_seconds},
            "samples_sha256": sha256_file(csv_path) if csv_path.is_file() else None,
        })
