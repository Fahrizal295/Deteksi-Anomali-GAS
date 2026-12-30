from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.acquisition_control import AcquisitionLock
from src.acquisition_service import _write_row, run
from src.dashboard import AUTO_REFRESH_INTERVAL_SECONDS, _chart, freshness_state, load_readings
from src.models import SensorReading
from src.sensor_pipeline import SensorPipeline
from tests.sensor_fixtures import fitted_detector


def sensor_reading(index: int, *, valid: bool = True) -> SensorReading:
    return SensorReading(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index),
        monotonic_time=float(index),
        co_ppm=0.5 if valid else None,
        co2_ppm=390.0 if valid else None,
        temperature_c=25.0,
        humidity_rh=50.0,
        co2_status=0x0100,
        source="SENSOR",
        valid=valid,
        error=None if valid else "I2C error",
        co_valid=valid, co2_valid=valid, co_frame_id=index + 1, co_age_seconds=0.2,
        co_is_fresh=True, co_is_expired=False, co_frame_state="FRESH",
    )


def test_sensor_mode_pipeline_runs_without_model_and_keeps_safety_separate():
    pipeline = SensorPipeline(None, model_status="MODEL_UNAVAILABLE")

    row = pipeline.process(sensor_reading(0))

    assert row["model_status"] == "MODEL_UNAVAILABLE"
    assert row["if_status"] == "MODEL_UNAVAILABLE"
    assert row["anomaly_score"] is None
    assert row["safety_status"] == "NORMAL"
    assert row["co2_status"] == 256


def test_sensor_mode_writes_without_model_using_fake_readers(tmp_path):
    class FakeCO:
        def start(self):
            pass

        def read(self):
            return sensor_reading(0)

        def stop(self):
            pass

    class FakeCO2:
        def open(self):
            pass

        def read(self):
            reading = sensor_reading(0)
            return SensorReading(
                reading.timestamp,
                reading.monotonic_time,
                None,
                reading.co2_ppm,
                reading.temperature_c,
                reading.humidity_rh,
                reading.co2_status,
                reading.source,
                reading.valid,
            )

        def close(self):
            pass

    output = tmp_path / "sensor_live.csv"
    run(
        output,
        tmp_path / "missing-model.joblib",
        tmp_path / "control.json",
        max_samples=1,
        lock_path=tmp_path / "service.lock",
        sensor_readers_factory=lambda: (FakeCO(), FakeCO2()),
        sleep_fn=lambda _: None,
        platform_name="posix",
    )

    frame = load_readings(output)
    assert len(frame) == 1
    assert frame.iloc[0]["model_status"] == "MODEL_UNAVAILABLE"
    assert frame.iloc[0]["if_status"] == "MODEL_UNAVAILABLE"
    assert frame.iloc[0]["safety_status"] == "NORMAL"


def test_sensor_mode_pipeline_uses_compatible_model_when_available():
    pipeline = SensorPipeline(fitted_detector(), model_status="READY")

    rows = [pipeline.process(sensor_reading(index)) for index in range(6)]

    assert rows[-1]["model_status"] == "READY"
    assert rows[-1]["feature_ready"] is True
    assert rows[-1]["anomaly_score"] is not None
    assert rows[-1]["if_status"] in {"NORMAL", "ANOMALY"}


def test_invalid_sensor_data_never_becomes_normal_safety_status():
    pipeline = SensorPipeline(None, model_status="MODEL_UNAVAILABLE")

    row = pipeline.process(sensor_reading(0, valid=False))

    assert row["valid"] is False
    assert row["safety_status"] == "SENSOR ERROR"
    assert row["if_status"] == "SENSOR ERROR"
    assert row["co_ma"] is None


def test_frame_age_exclusion_preserves_operational_threshold_and_unavailable_model():
    pipeline = SensorPipeline(None, instrument=True)
    stale = replace(sensor_reading(0), co_ppm=35.0, co_age_seconds=1.500001)
    row = pipeline.process(stale)
    assert row["valid"] is True
    assert row["safety_status"] == "THRESHOLD ALERT"
    assert row["if_status"] == row["model_status"] == "MODEL_UNAVAILABLE"
    assert row["co_ma"] is row["anomaly_score"] is row["if_prediction"] is None
    assert not row["feature_ready"] and not pipeline.valid_samples
    assert row["status_ms"] is not None
    with pytest.raises(ValueError, match="source SENSOR"):
        pipeline.process(replace(stale, source="DUMMY"))


def test_live_csv_grows_and_dashboard_reads_new_rows(tmp_path):
    output = tmp_path / "live_sensor_readings.csv"
    pipeline = SensorPipeline(None, model_status="MODEL_UNAVAILABLE")

    for index in range(2):
        _write_row(output, pipeline.process(sensor_reading(index)))

    frame = load_readings(output)
    assert len(frame) == 2
    assert frame.iloc[-1]["co2_status"] == 256
    assert frame.iloc[-1]["if_status"] == "MODEL_UNAVAILABLE"


def test_live_csv_rejects_incompatible_existing_header(tmp_path):
    output = tmp_path / "old.csv"
    output.write_text("timestamp,co_ppm,co2_ppm\n", encoding="utf-8")

    with pytest.raises(ValueError, match="incompatible header"):
        _write_row(output, SensorPipeline(None).process(sensor_reading(0)))

    assert output.read_text(encoding="utf-8") == "timestamp,co_ppm,co2_ppm\n"


def test_post_reboot_live_feed_recovers_after_a_torn_csv_record(tmp_path):
    output = tmp_path / "live.csv"
    leading = "timestamp,source,error\n2026-01-01T00:00:00Z,SENSOR,\n"
    torn = '2026-01-01T00:00:01Z,SENSOR,"partial'
    first_after_reboot = '2026-01-01T00:00:02Z,SENSOR,"other"\n'
    complete = '2026-01-01T00:00:03Z,SENSOR,"line one\nline two"\n'
    contents = leading + torn + first_after_reboot + complete
    output.write_bytes(contents.encode("utf-8"))

    frame = load_readings(output)
    assert frame["timestamp"].dt.second.tolist() == [0, 3]
    assert frame.iloc[-1]["error"] == "line one\nline two"
    assert output.read_bytes() == contents.encode("utf-8")

    output.write_bytes((contents + "2026-01-01T00:00:04Z,DUMMY,\n").encode("utf-8"))
    assert load_readings(output).empty


def test_live_writer_separates_a_torn_tail_from_the_next_record(tmp_path):
    path = tmp_path / "live.csv"
    pipeline = SensorPipeline(None)
    _write_row(path, pipeline.process(sensor_reading(0)))
    with path.open("ab") as handle:
        handle.write(b'2026-01-01T00:00:01Z,0,"partial')
    before = path.read_bytes()

    _write_row(path, pipeline.process(sensor_reading(2)))

    assert path.read_bytes().startswith(before + b"\n")
    assert load_readings(path)["timestamp"].dt.second.tolist() == [0, 2]


def test_dashboard_rejects_mixed_feed_without_displaying_concentrations(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    output = tmp_path / "live.csv"
    row = SensorPipeline(None).process(sensor_reading(0))
    _write_row(output, row)
    monkeypatch.setenv("GAS_DATA_FILE", str(output))
    script = Path(__file__).resolve().parents[1] / "src/dashboard.py"
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    pd.DataFrame([row, {**row, "source": "DUMMY", "co_ppm": 111}]).to_csv(output, index=False)
    assert load_readings(output).empty
    app = AppTest.from_file(script).run()
    assert not app.exception
    assert all(metric.value != "111" for metric in app.metric)
    assert any(metric.label == "Model" and metric.value == "MODEL UNAVAILABLE" for metric in app.metric)
    assert not app.radio and not app.selectbox


def test_startup_failure_records_sensor_error_without_fictitious_measurement(tmp_path):
    def no_readers():
        raise OSError("UART unavailable")

    output = tmp_path / "live.csv"
    with pytest.raises(RuntimeError, match="SENSOR ERROR"):
        run(output, tmp_path / "missing-model.joblib", tmp_path / "control.json",
            lock_path=tmp_path / "lock", sensor_readers_factory=no_readers, platform_name="posix")
    frame = load_readings(output)
    assert len(frame) == 1
    assert frame.loc[0, "safety_status"] == "SENSOR ERROR"
    assert frame.loc[0, "model_status"] == "MODEL_UNAVAILABLE"
    assert pd.isna(frame.loc[0, ["co_ppm", "co2_ppm", "anomaly_score"]]).all()


def test_dashboard_freshness_states():
    now = pd.Timestamp("2026-01-01T00:00:10Z")
    live = pd.DataFrame({"timestamp": ["2026-01-01T00:00:09Z"]})
    stale = pd.DataFrame({"timestamp": ["2026-01-01T00:00:00Z"]})
    empty = pd.DataFrame()

    assert freshness_state(live, now=now, stale_after_seconds=3) == ("LIVE", 1.0)
    assert freshness_state(stale, now=now, stale_after_seconds=3) == ("STALE", 10.0)
    assert freshness_state(empty, now=now) == ("OFFLINE", None)


def test_dashboard_uses_periodic_streamlit_refresh():
    assert AUTO_REFRESH_INTERVAL_SECONDS == 2


def test_dashboard_chart_breaks_lines_after_an_acquisition_gap():
    timestamps = pd.to_datetime(
        ["2026-12-09T21:40:10Z", "2026-12-09T21:40:11Z", "2026-12-10T01:28:10Z"],
        utc=True,
    )
    frame = pd.DataFrame({"timestamp": timestamps, "co2_ppm": [410, 408, 2310], "co2_ma": [409.0, 409.2, 2310.0]})

    raw, moving_average = _chart(frame, "co2_ppm", "co2_ma", 1000, "CO2").data

    for trace, column in ((raw, "co2_ppm"), (moving_average, "co2_ma")):
        assert trace.connectgaps is False
        assert pd.to_datetime(trace.x, utc=True).tolist() == [timestamps[0], timestamps[1], timestamps[2], timestamps[2]]
        assert pd.isna(trace.y[2])
        assert [trace.y[i] for i in (0, 1, 3)] == frame[column].tolist()


def test_acquisition_lock_rejects_second_instance(tmp_path):
    path = tmp_path / "acquisition.lock"
    with AcquisitionLock(path):
        with pytest.raises(RuntimeError, match="already holds lock"):
            with AcquisitionLock(path):
                pass
