import csv
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from src import acquisition_service
from src.gradual_characterization import characterize
from src.models import SensorReading
from src.provenance import explicit_utc, sha256_file
from src.trial_stability import MAX_ATTEMPTS, STABLE_SAMPLES, StabilityWindow, stabilize


def archived(trial, phase):
    path = Path(f"data/reports/{phase}/{trial}/samples.csv")
    if not path.is_file():
        pytest.skip("Sealed SENSOR pilot has not been transferred")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def as_reading(row):
    return SensorReading(
        timestamp=explicit_utc(row["timestamp"]),
        monotonic_time=float(row["monotonic_time"]),
        co_ppm=float(row["co_ppm"]) if row["co_ppm"] else None,
        co2_ppm=float(row["co2_ppm"]) if row["co2_ppm"] else None,
        co2_status=int(row["co2_status"]) if row["co2_status"] else None,
        co_valid=row["co_valid"] == "True",
        co2_valid=row["co2_valid"] == "True",
        source=row["source"], valid=row["valid"] == "True", error=row["error"] or None,
    )


class ReplayClock:
    now = 0.0

    def clock(self):
        return self.now

    def monotonic_ns(self):
        return round(self.now * 1_000_000_000)

    def sleep(self, seconds):
        self.now += seconds


def test_real_startup_transients_are_rejected_in_both_pilots():
    for trial, phase, spike in (
        ("pilot_s2_001", "phase_11_2", 0), ("pilot_s2_002", "phase_11_2_1", 1),
    ):
        sample = archived(trial, phase)
        gate = StabilityWindow()
        states = [gate.observe(as_reading(row), index)[1] for index, row in enumerate(sample[:30])]
        assert states[spike] == "AT_OR_ABOVE_OPERATIONAL_THRESHOLD"
        if trial == "pilot_s2_001":
            assert "PASSED" not in states
        else:
            assert states.index("PASSED") > spike + STABLE_SAMPLES - 1


def test_failed_stability_seals_its_own_audit(tmp_path):
    failed_reading = as_reading(archived("pilot_s2_001", "phase_11_2")[0])
    clock = ReplayClock()
    with pytest.raises(RuntimeError, match="timed out"):
        stabilize(tmp_path/"pretrial", "test_s2_001", lambda: failed_reading, clock=clock.clock, sleep=clock.sleep)
    folder = tmp_path/"pretrial"
    manifest = json.loads((folder/"stabilization_manifest.json").read_text())
    assert manifest["status"] == "FAILED" and manifest["observations"] == MAX_ATTEMPTS
    assert manifest["samples_sha256"] == sha256_file(folder/"stabilization_samples.csv")
    assert not (tmp_path/"samples.csv").exists()


def test_final_stability_uses_the_identical_sensor_handles_before_first_official_slot(tmp_path, monkeypatch):
    actual = iter(map(as_reading, archived("pilot_s2_002", "phase_11_2_1")))
    events = []
    audit = tmp_path/"stabilization"
    clock = ReplayClock()

    class CO:
        def start(self):
            events.append("co_start")

        def stop(self):
            events.append("co_stop")

    class CO2:
        def open(self):
            events.append("co2_open")

        def close(self):
            events.append("co2_close")

    co, co2 = CO(), CO2()

    def read(sensor1, sensor2):
        assert sensor1 is co and sensor2 is co2
        events.append("read")
        return next(actual)

    class Sink:
        trial_id = "test_s2_001"

        def write_sample(self, row):
            events.append("official")

        def write_cycle_timing(self, timing):
            assert timing.release_slot_index == 0

    @contextmanager
    def open_experiment(**kwargs):
        manifest = json.loads((audit/"stabilization_manifest.json").read_text())
        assert manifest["status"] == "PASSED"
        assert manifest["samples_sha256"] == sha256_file(audit/"stabilization_samples.csv")
        events.append("manifest")
        yield Sink()

    class Detector:
        artifact_manifest = {"training_datasets": []}

        def predict(self, features):
            return features.assign(is_anomaly=False, anomaly_score=float("nan"))

    monkeypatch.setattr(acquisition_service.IsolationForestDetector, "load", lambda *args: Detector())
    monkeypatch.setattr(acquisition_service, "_sensor_reading", read)
    monkeypatch.setattr(acquisition_service, "open_experiment", open_experiment)
    monkeypatch.setattr(acquisition_service, "create_trial_events", lambda _: None)
    acquisition_service.run(
        tmp_path/"unused.csv", tmp_path/"unused.joblib", tmp_path/"control.json",
        1, tmp_path/"lock", lambda: (co,co2), clock.sleep, "posix", trial_id="test_s2_001",
        scenario_id="S2", dataset_role="TESTING", experiments_dir=tmp_path/"experiments",
        stabilization_dir=audit, clock=clock.clock, clock_ns=clock.monotonic_ns,
    )
    assert events.count("co_start")==events.count("co2_open")==1
    assert events.index("manifest") < events.index("official")
    assert events.index("manifest") >= STABLE_SAMPLES + 2
    assert events[-2:] == ["co_stop","co2_close"]


def test_characterization_is_observational_on_both_sealed_s2_pilots():
    first=characterize(archived("pilot_s2_001","phase_11_2"),30,150)
    second=characterize(archived("pilot_s2_002","phase_11_2_1"),30,150)
    assert first["checks"]["maximum_positive_rate"]=="FAIL"
    assert second["checks"]["maximum_positive_rate"]=="PASS"
    assert second["checks"]["p95_positive_rate"]=="PASS"
    assert second["checks"]["continuous_increase"]=="PASS"
    assert second["rolling_10s"]["positive"] <= second["rolling_10s"]["eligible"]
    assert all("ground_truth" not in row and "feature_ready" not in row for row in second["per_sample"])
