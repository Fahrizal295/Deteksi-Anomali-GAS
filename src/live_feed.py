"""Read a live feed only when its provenance identifies SENSOR measurements."""

import csv
import re
from io import StringIO
from pathlib import Path

import pandas as pd

from .config import DEFAULT_CONFIG
from .preprocessing import moving_average
from .warning_manager import WarningManager, WarningStatus


BASELINE_MODE = "BASELINE COLLECTION"
_LIVE_RECORD_START = re.compile(r'^"?\d{4}-\d{2}-\d{2}[T ]\d{2}:')


def baseline_feed_active(path: Path) -> bool:
    return path.resolve().name.startswith("baseline_")


def _baseline_monitoring_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Present baseline rows as a live feed without modifying the acquisition CSV."""
    required = {"session_id", "sample_id", "valid", "co_valid", "co2_valid", "co_ppm", "co2_ppm", "error"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    co = pd.to_numeric(frame["co_ppm"], errors="coerce")
    co2 = pd.to_numeric(frame["co2_ppm"], errors="coerce")
    valid = (
        frame[["valid", "co_valid", "co2_valid"]].eq(True).all(axis=1)
        & frame["timestamp"].notna()
        & (frame["error"].isna() | frame["error"].eq(""))
        & co.ge(0) & co.lt(float("inf"))
        & co2.ge(0) & co2.lt(float("inf"))
    )
    frame["valid"] = valid
    frame["co_ma"] = float("nan")
    frame["co2_ma"] = float("nan")
    window = DEFAULT_CONFIG.moving_average_window
    frame.loc[valid, "co_ma"] = pd.Series(moving_average(co[valid].tolist(), window), index=frame.index[valid], dtype=float)
    frame.loc[valid, "co2_ma"] = pd.Series(moving_average(co2[valid].tolist(), window), index=frame.index[valid], dtype=float)
    frame["monitoring_mode"] = BASELINE_MODE
    frame["model_status"] = "MODEL_UNAVAILABLE"
    frame["if_status"] = WarningStatus.SENSOR_ERROR.value
    frame.loc[valid, "if_status"] = "MODEL_UNAVAILABLE"
    frame["anomaly_score"] = pd.NA
    frame["is_anomaly"] = pd.NA
    frame["safety_status"] = WarningStatus.SENSOR_ERROR.value
    warning = WarningManager()
    frame.loc[valid, "safety_status"] = [warning.evaluate(c, c2).value for c, c2 in zip(co[valid], co2[valid])]
    frame["status"] = frame["safety_status"]
    return frame


def _read_live_csv(path: Path) -> pd.DataFrame:
    """Read complete records and resynchronize at each live timestamp after a torn append."""
    with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as source:
        header = source.readline()
        fields = next(csv.reader([header], strict=True), [])
        if not fields or fields[0] != "timestamp" or "source" not in fields:
            return pd.DataFrame()
        clean = StringIO()
        clean.write(header)

        def keep_record(lines: list[str]) -> None:
            if not lines:
                return
            try:
                reader = csv.reader(lines, strict=True)
                row = next(reader, [])
                record = "".join(lines[:reader.line_num])
                record.encode("utf-8")
            except (csv.Error, UnicodeError):
                return
            if record.endswith("\n") and len(row) == len(fields):
                clean.write(record)

        pending: list[str] = []
        for line in source:
            if _LIVE_RECORD_START.match(line):
                keep_record(pending)
                pending = [line]
            elif pending:
                pending.append(line)
        keep_record(pending)
    clean.seek(0)
    identity_types = {"trial_id": str, "scenario_id": str, "sample_index": str, "sample_id": str}
    return pd.read_csv(clean, dtype=identity_types if "trial_id" in fields else None)


def read_sensor_feed(path: Path) -> pd.DataFrame:
    try:
        source_path = path.resolve()
        baseline = baseline_feed_active(source_path)
        frame = pd.read_csv(source_path) if baseline else _read_live_csv(source_path)
    except (OSError, ValueError, csv.Error, RuntimeError):
        return pd.DataFrame()
    if "source" not in frame or "timestamp" not in frame or not frame["source"].eq("SENSOR").fillna(False).all():
        return pd.DataFrame()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True, errors="coerce")
    if baseline:
        frame = _baseline_monitoring_view(frame)
    frame.attrs["feed_path"] = str(source_path)
    return frame
