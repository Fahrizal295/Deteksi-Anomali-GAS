import csv
import json

import pytest
from datetime import datetime, timezone

from src.acquisition_service import BASELINE_FIELDS, _sensor_reading, collect_baseline
from src.models import SensorReading
from src.provenance import manifest_path, sha256_file
from src.sensors.ze07_co import ZE07Snapshot
from src.validation import validate_reading


class FakeReader:
    def __init__(self, reading):
        self.reading = reading
        self.closed = False

    def read(self):
        return self.reading

    def close(self):
        self.closed = True


class SnapshotReader:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self.diagnostics = {"timeouts": 1, "thread_error": "ZE07-CO UART timeout"}

    def snapshot(self):
        return self._snapshot


def sensor_readings():
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    co = SensorReading(timestamp, 1.0, 0.5, None, source="SENSOR")
    co2 = SensorReading(timestamp, 1.0, None, 391.0, 25.0, 50.0, 0, "SENSOR")
    return co, co2


@pytest.mark.parametrize(("purpose", "session_id"), [
    ("TRAINING_BASELINE", "baseline_sensor_004"),
    ("VALIDATION_BASELINE", "baseline_sensor_005"),
])
def test_collect_baseline_writes_sensor_fields_and_manifest_without_model(tmp_path, purpose, session_id):
    co, co2 = sensor_readings()
    co_reader = FakeReader(co)
    co2_reader = FakeReader(co2)
    current = [0.0]

    def clock():
        return current[0]

    def sleep(seconds):
        current[0] += max(seconds, 1.0)

    output = tmp_path / "baseline.csv"
    count = collect_baseline(
        3.0, output, session_id=session_id, purpose=purpose, notes="Unit test reader fixture", co_reader=co_reader, co2_reader=co2_reader,
        clock=clock, sleep_fn=sleep,
    )
    assert count == 3
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == BASELINE_FIELDS
    assert len(rows) == 3
    assert [row["sample_id"] for row in rows] == ["0", "1", "2"]
    assert {row["session_id"] for row in rows} == {session_id}
    manifest = json.loads(manifest_path(output).read_text(encoding="utf-8"))
    assert manifest["sha256"] == sha256_file(output)
    assert manifest["source"] == "SENSOR" and manifest["status"] == "COMPLETED"
    assert manifest["purpose"] == purpose
    assert rows[0]["co_ppm"] == "0.5"
    assert rows[0]["co2_ppm"] == "391.0"
    assert rows[0]["temperature_c"] == "25.0"
    assert rows[0]["valid"] == "True"
    assert rows[0]["co_timestamp"]
    assert rows[0]["co2_timestamp"]
    assert float(rows[0]["cycle_end_monotonic"]) >= float(rows[0]["cycle_start_monotonic"])
    assert rows[0]["co_diagnostics"] == "{}"
    assert rows[0]["co2_diagnostics"] == "{}"


def test_reserved_validation_baseline_requires_explicit_purpose(tmp_path):
    output = tmp_path / "baseline.csv"
    with pytest.raises(ValueError, match="requires purpose VALIDATION_BASELINE"):
        collect_baseline(1.0, output, session_id="baseline_sensor_005", notes="Unit test fixture")
    assert not output.exists()


def test_collect_baseline_does_not_overwrite_existing_rows(tmp_path):
    co, co2 = sensor_readings()
    output = tmp_path / "baseline.csv"
    current = [0.0]

    def clock():
        return current[0]

    def sleep(seconds):
        current[0] += max(seconds, 1.0)

    kwargs = {"session_id": "baseline-1", "notes": "Unit test reader fixture",
              "co_reader": FakeReader(co), "co2_reader": FakeReader(co2), "clock": clock, "sleep_fn": sleep}
    collect_baseline(1.0, output, **kwargs)
    originals = output.read_bytes(), manifest_path(output).read_bytes()
    with pytest.raises(FileExistsError):
        collect_baseline(1.0, output, **kwargs)
    assert (output.read_bytes(), manifest_path(output).read_bytes()) == originals


def test_collect_baseline_handles_ctrl_c_and_keeps_partial_csv(tmp_path):
    co, co2 = sensor_readings()

    class InterruptingReader(FakeReader):
        calls = 0

        def read(self):
            self.calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt
            return self.reading

    output = tmp_path / "baseline.csv"
    count = collect_baseline(
        3.0, output, session_id="baseline-1", notes="Unit test reader fixture", co_reader=InterruptingReader(co), co2_reader=FakeReader(co2),
        clock=lambda: 0.0, sleep_fn=lambda _: None,
    )
    assert count == 1
    assert output.exists()
    assert json.loads(manifest_path(output).read_text())["status"] == "INTERRUPTED"


def test_partial_sensor_failure_keeps_other_sensor_value_and_diagnostics():
    co, _ = sensor_readings()

    class FailingReader:
        def read(self):
            raise TimeoutError("measurement not ready")

    combined = validate_reading(_sensor_reading(FakeReader(co), FailingReader()))
    assert combined.co_ppm == 0.5
    assert combined.co2_ppm is None
    assert combined.co_valid is True
    assert combined.co2_valid is False
    assert "STCC4:" in (combined.co2_error or "")
    assert "invalid co2_ppm" in (combined.error or "")


def test_fresh_valid_frame_ignores_historical_background_timeout():
    co, co2 = sensor_readings()
    snapshot = ZE07Snapshot(co, 7, 0.2, True, False, "FRESH", "ZE07-CO UART timeout")

    combined = validate_reading(_sensor_reading(SnapshotReader(snapshot), FakeReader(co2)))

    assert combined.valid is True
    assert combined.co_valid is True
    assert combined.co_error is None
    assert combined.error is None
    assert "ZE07-CO UART timeout" in (combined.co_diagnostics or "")


def test_reused_valid_frame_is_valid_but_not_fresh_for_training():
    co, co2 = sensor_readings()
    snapshot = ZE07Snapshot(co, 7, 0.8, False, False, "REUSED", "ZE07-CO UART timeout")

    combined = validate_reading(_sensor_reading(SnapshotReader(snapshot), FakeReader(co2)))

    assert combined.valid is True
    assert combined.co_valid is True
    assert combined.co_is_fresh is False
    assert combined.co_frame_state == "REUSED"


def test_expired_frame_is_invalid_but_value_is_retained():
    co, co2 = sensor_readings()
    snapshot = ZE07Snapshot(co, 7, 1.6, False, True, "EXPIRED", "ZE07-CO UART timeout")

    combined = validate_reading(_sensor_reading(SnapshotReader(snapshot), FakeReader(co2)))

    assert combined.valid is False
    assert combined.co_valid is False
    assert combined.co_ppm == 0.5
    assert combined.co_error == "ZE07-CO: frame expired"


def test_no_frame_is_invalid():
    _, co2 = sensor_readings()
    snapshot = ZE07Snapshot(None, None, None, False, False, "NO_FRAME", "ZE07-CO UART timeout")

    combined = validate_reading(_sensor_reading(SnapshotReader(snapshot), FakeReader(co2)))

    assert combined.valid is False
    assert combined.co_valid is False
    assert combined.co_error == "ZE07-CO: ZE07-CO UART timeout"
