"""Direct schedule measurements and derived metrics for experiment cycles."""

from __future__ import annotations

from dataclasses import dataclass
from math import ulp
from pathlib import Path

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000
TIMING_FILE = "cycle_timing.csv"
TIMING_POLICY = {
    "timing_schema_version": "1.0",
    "instrumentation_version": "1.0",
    "clock": "time.monotonic_ns (same monotonic clock as time.monotonic scheduler)",
    "scheduled_release": "existing fixed-rate next_tick, rounded to integer nanoseconds",
    "deadline": "scheduled release plus configured period; completion exactly at the deadline is met",
    "cycle_start_boundary": "immediately before the sensor acquisition call",
    "acquisition_boundary": "complete sensor acquisition call, including reading assembly",
    "pipeline_boundary": "SensorPipeline.process entry to return",
    "completion_boundary": "after samples.csv row write and Python stream flush; before timing ledger append",
    "skipped_slots": "scheduled slot indices bypassed without a cycle; no skipped slots in the catch-up scheduler",
    "deadline_miss_rate": "missed timing-eligible cycles divided by timing-eligible cycles; excludes skipped slots",
}
RELEASE_FIELDS = ("release_slot_index", "scheduled_release_monotonic_ns", "scheduled_deadline_monotonic_ns")
ENDPOINT_FIELDS = (
    "actual_cycle_start_monotonic_ns", "acquisition_finish_monotonic_ns",
    "pipeline_finish_monotonic_ns", "actual_cycle_finish_monotonic_ns",
)
TIMING_FIELDS = ("trial_id", "sample_index") + RELEASE_FIELDS + ENDPOINT_FIELDS
DIRECT_SERIES = ("cycle_execution_ms", "schedule_start_delay_ms", "deadline_lateness_ms", "acquisition_time_ms")
DIRECT_FIELDS = DIRECT_SERIES + ("deadline_missed", "skipped_sampling_slots", "backlog_slots_at_start")


def timing_configuration(period_seconds: float) -> dict:
    return {**TIMING_POLICY, "sampling_period_ns": round(period_seconds * NS_PER_SECOND)}


@dataclass(frozen=True)
class CycleTiming:
    release_slot_index: int
    scheduled_release_monotonic_ns: int
    scheduled_deadline_monotonic_ns: int
    actual_cycle_start_monotonic_ns: int | None
    acquisition_finish_monotonic_ns: int | None
    pipeline_finish_monotonic_ns: int | None
    actual_cycle_finish_monotonic_ns: int | None

    def metrics(self, period_ns: int, previous: CycleTiming | None = None) -> dict:
        slot, release, deadline = (getattr(self, key) for key in RELEASE_FIELDS)
        start, acquired, processed, finish = (getattr(self, key) for key in ENDPOINT_FIELDS)
        if slot < 0 or release < 0 or period_ns <= 0 or deadline - release != period_ns:
            raise ValueError("Invalid cycle timing release or scheduled deadline")
        previous_slot = -1 if previous is None else previous.release_slot_index
        skipped = slot - previous_slot - 1
        if skipped < 0:
            raise ValueError("Cycle timing slot indices must increase")
        if previous is not None:
            elapsed = release - previous.scheduled_release_monotonic_ns
            tolerance = max(2, 2 * ulp(release / NS_PER_SECOND) * NS_PER_SECOND)
            if elapsed <= 0 or abs(elapsed - (skipped + 1) * period_ns) > tolerance:
                raise ValueError("Cycle timing releases do not follow the scheduled period")
            if start is not None and previous.actual_cycle_finish_monotonic_ns is not None and (
                start < previous.actual_cycle_finish_monotonic_ns
            ):
                raise ValueError("Cycle timing start precedes completion of the previous cycle")
        known = [stamp for stamp in (start, acquired, processed, finish) if stamp is not None]
        if any(stamp < 0 for stamp in known) or any(b < a for a, b in zip(known, known[1:])):
            raise ValueError("Invalid monotonic cycle timing order")
        if len(known) != len(ENDPOINT_FIELDS):
            return {**dict.fromkeys(DIRECT_FIELDS), "skipped_sampling_slots": skipped}
        return {
            "cycle_execution_ms": (finish - start) / NS_PER_MS,
            "schedule_start_delay_ms": (start - release) / NS_PER_MS,
            "deadline_lateness_ms": max(0, finish - deadline) / NS_PER_MS,
            "acquisition_time_ms": (acquired - start) / NS_PER_MS,
            "deadline_missed": finish > deadline,
            "skipped_sampling_slots": skipped,
            "backlog_slots_at_start": max(0, start - release) // period_ns,
        }


def read_cycle_timing(folder: Path, manifest: dict) -> dict[int, dict]:
    """Read the sealed ledger. Missing endpoints remain unavailable."""
    from .ground_truth import read_csv_rows

    config = manifest.get("cycle_timing")
    if config is None:
        return {}
    expected = timing_configuration(manifest["sampling_interval_seconds"])
    if config != expected:
        raise ValueError("Incompatible cycle timing configuration")
    result = {}
    previous = None
    for row in read_csv_rows(folder / TIMING_FILE, TIMING_FIELDS):
        if row["trial_id"] != manifest["trial_id"]:
            raise ValueError("Cycle timing trial identity mismatch")
        index = _natural(row["sample_index"], "sample_index")
        if index >= manifest["sample_count"] or index in result or result and index <= next(reversed(result)):
            raise ValueError("Cycle timing sample indices must be distinct, increasing and present in samples.csv")
        raw = {key: _natural(row[key], key) for key in RELEASE_FIELDS}
        raw.update({key: _natural(row[key], key) if row[key] else None for key in ENDPOINT_FIELDS})
        timing = CycleTiming(**raw)
        metrics = timing.metrics(config["sampling_period_ns"], previous)
        if index != (next(reversed(result)) + 1 if result else 0):
            # A missing ledger row may be an executed sample. Its slots cannot be claimed as skipped.
            metrics["skipped_sampling_slots"] = None
        result[index] = {**raw, **metrics}
        previous = timing
    if len(result) != manifest.get("timing_record_count"):
        raise ValueError("Cycle timing row count does not match the finalized manifest")
    return result


def _natural(raw: str, field: str) -> int:
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError(f"{field} must be a nonnegative integer in the cycle timing ledger")
    return int(raw)
