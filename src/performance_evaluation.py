"""Evaluate event timing, pipeline computation, and sampling from saved trials."""

from __future__ import annotations
from .scenario_correction import effective_scenario

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .cycle_timing import DIRECT_FIELDS, DIRECT_SERIES, RELEASE_FIELDS, ENDPOINT_FIELDS, TIMING_POLICY, read_cycle_timing
from .experiment_logging import EXPERIMENT_FIELDS, EXPERIMENT_SCHEMA_VERSION
from .ground_truth import (
    LABEL_FIELDS, Interval, evaluation_input, if_exclusion_reasons, label_paths, match_sample_intervals, parse_boolean,
    parse_utc, read_csv_rows, read_trial_intervals, read_trial_manifest,
)
from .offline_evaluation import (
    compatibility_group, stored_ground_truth, trial_input_issue, validate_event_label,
    verify_evaluation_inputs, write_evaluation_csv,
)
from .provenance import seal_evaluation
from .warning_manager import WarningStatus

STAGES = ("preprocessing_ms", "inference_ms", "status_ms", "processing_total_ms")
WORKLOADS = ("history_size", "inference_ready_rows")
CATEGORIES = ("WARM_UP", "VALID_INFERENCE", "MODEL_UNAVAILABLE",
              "INVALID_SAMPLE", "INVALID_INFERENCE")
CHANNELS = ("IF", "OPERATIONAL")
POSITIVE_WARNINGS = {WarningStatus.EARLY_WARNING.value, WarningStatus.THRESHOLD_ALERT.value}
OPERATIONAL_STATUSES = POSITIVE_WARNINGS | {WarningStatus.NORMAL.value}
PERFORMANCE_SCHEMA_VERSION = "1.2"
EVENT_ELIGIBILITY = {
    "minimum_coverage_for_miss": 0.8,
    "minimum_covered_slots_for_miss": 2,
    "coverage_basis": "distinct scheduled slots with a valid in-event decision / all expected slots",
    "slot_basis": "measurement time binned from independent event onset at the manifest sampling interval",
    "event_interval": "inclusive onset, exclusive end for both measurement and decision",
    "positive_detection": "one valid in-event positive decision is sufficient",
    "decision_time_validation": "explicit UTC offset, decision at or after measurement",
    "ground_truth": "independent anomaly intervals only; ambiguous intervals are audited",
    "rate_denominator": "DETECTED + coverage-qualified MISSED, per channel",
}
IDENTITY = (
    "scope", "performance_group_id", "classification_group_id", "source", "os", "hardware_platform",
    "model_sha256", "trial_id", "scenario_id", "trial_count",
)
STAT_FIELDS = ("count", "minimum", "maximum", "mean", "median", "standard_deviation", "p95")
EVENT_FIELDS = IDENTITY + ("event_id", "label_source", "affected_gas", "time_basis", "event_onset", "event_end")
EVENT_COVERAGE_FIELDS = ("expected_slots", "covered_slots", "decision_coverage", "valid_inference_coverage")
DETECTION_FIELDS = EVENT_FIELDS + (
    "evaluation_type", "status", "event_eligible", "detection_time", "detection_latency_s",
    "event_sample_count", "model_availability", "model_available_samples", "model_unavailable_samples",
    "invalid_sensor_samples", "warm_up_samples", "invalid_prediction_samples",
    "missing_decision_count", "invalid_decision_count", "outside_event_decision_count",
) + EVENT_COVERAGE_FIELDS
WARNING_FIELDS = EVENT_FIELDS + (
    "crossing_basis", "status", "threshold_crossing_time", "first_early_warning_time",
    "early_warning_lead_time_s", "missing_decision_count", "invalid_decision_count",
)
TEMPORAL_SUMMARY_FIELDS = IDENTITY + (
    "event_count", "invalid_event_trials", "reference_unavailable_trials", "no_anomaly_event_trials",
)
DETECTION_SUMMARY_FIELDS = TEMPORAL_SUMMARY_FIELDS + (
    "evaluation_type", "total_ground_truth_events", "eligible_events", "detected_events", "missed_events",
    "model_unavailable_events", "mixed_model_availability_events", "insufficient_data_events",
    "invalid_ground_truth_events", "event_detection_rate", "missed_event_rate",
    "missing_decision_count", "invalid_decision_count", "outside_event_decision_count",
) + EVENT_COVERAGE_FIELDS + STAT_FIELDS
WARNING_SUMMARY_FIELDS = TEMPORAL_SUMMARY_FIELDS + (
    "crossing_basis", "threshold_crossing_events", "early_warning_events", "no_early_warning_events",
    "no_threshold_crossing_events", "reference_unavailable_events", "insufficient_decision_events", "early_warning_rate",
    "missing_decision_count", "invalid_decision_count",
) + STAT_FIELDS
COMPUTATION_FIELDS = IDENTITY + ("category", "stage", "sample_count", "excluded_missing_count") + STAT_FIELDS + tuple(
    f"{workload}_{suffix}" for workload in WORKLOADS for suffix in ("pair_count", "pearson_r")
)
SAMPLING_SERIES = ("interval_s", "jitter_s", "acquisition_duration_ms", "processing_duration_ms")
TIMING_SERIES = DIRECT_SERIES + ("missed_deadline_lateness_ms",)
DEADLINE_CYCLE_FIELDS = IDENTITY + (
    "sample_index", "measurement_timestamp", "timing_eligible",
) + RELEASE_FIELDS + ENDPOINT_FIELDS + DIRECT_FIELDS
SAMPLING_FIELDS = IDENTITY + (
    "sampling_basis", "target_interval_s", "total_samples", "possible_intervals",
    "excluded_intervals", "effective_frequency_hz", "mean_absolute_jitter_s", "observed_overruns",
    "observed_overrun_rate", "acquisition_duration_excluded_count", "processing_duration_excluded_count",
    "total_recorded_cycles", "timing_ledger_records", "timing_eligible_cycles", "deadline_observations", "timing_coverage",
    "deadline_met_count", "deadline_missed_count", "deadline_miss_rate",
    "skipped_sampling_slots", "slot_audit_observations", "cycle_timing_status",
) + tuple(f"{series}_{metric}" for series in SAMPLING_SERIES + TIMING_SERIES for metric in STAT_FIELDS)

@dataclass
class Sample:
    row: dict[str, str]
    valid: bool
    if_eligible: bool
    category: str
    durations: dict[str, float | None]
    workload: dict[str, int | None]
    measurement: datetime
    decision: datetime | None
    decision_status: str
    model_available: bool
    feature_ready: bool


@dataclass
class Trial:
    path: Path
    manifest: dict
    classification_group: str
    performance_group: str
    configuration: dict
    target: float | None = None
    exclusion: str | None = None
    event_status: str | None = None
    event_error: str | None = None
    samples: list[Sample] = field(default_factory=list)
    detections: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    sampling: dict[str, list[float]] = field(default_factory=dict)
    timing: list[dict] = field(default_factory=list)

    def identity(self) -> dict:
        return {
            "scope": "trial", "performance_group_id": self.performance_group,
            "classification_group_id": self.classification_group, "source": self.manifest["source"],
            "os": self.manifest.get("os"), "hardware_platform": self.manifest.get("hardware_platform"),
            "model_sha256": self.manifest.get("model_sha256"), "trial_id": self.manifest["trial_id"],
            "scenario_id": effective_scenario(self.manifest), "trial_count": 1,
        }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, **dict.fromkeys(STAT_FIELDS[1:])}
    return {
        "count": len(values), "minimum": min(values), "maximum": max(values),
        "mean": statistics.mean(values), "median": statistics.median(values),
        "standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "p95": float(np.percentile(values, 95, method="linear")),
    }


def _number(value, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be finite and nonnegative") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be finite and nonnegative")
    return number


def _workload(value: str, name: str) -> int | None:
    if not value:
        return None
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _category(valid: bool, ready: bool, reasons: list[str]) -> str:
    if not valid:
        return "INVALID_SAMPLE"
    if "MODEL_UNAVAILABLE" in reasons:
        return "MODEL_UNAVAILABLE"
    if not ready:
        return "WARM_UP"
    return "INVALID_INFERENCE" if "INVALID_IF_PREDICTION" in reasons else "VALID_INFERENCE"


def _rows(p: Path, revision: int):
    raw = read_csv_rows(p / "samples.csv", EXPERIMENT_FIELDS)
    labeled = read_csv_rows(label_paths(p, revision)[1], EXPERIMENT_FIELDS + LABEL_FIELDS)
    for raw_row, labeled_row in zip_longest(raw, labeled):
        if raw_row is None or labeled_row is None:
            raise IncompleteTrial("RAW_LABELED_COUNT_MISMATCH")
        if any(raw_row[key] != labeled_row[key] for key in EXPERIMENT_FIELDS):
            raise ValueError(f"Raw and labeled measurements disagree at sample {raw_row['sample_index']}")
        yield labeled_row


class IncompleteTrial(ValueError):
    """The trial should be reported but excluded from all aggregate results."""


def _sample(row: dict, trial: Trial, event: Interval | None, verify: bool) -> Sample:
    label = stored_ground_truth(row)
    if verify:
        validate_event_label(row, label, event)
    flag = parse_boolean(row["evaluation_eligible"], "evaluation_eligible")
    valid = parse_boolean(row["valid"], "valid")
    ready = parse_boolean(row["feature_ready"], "feature_ready")
    reasons = if_exclusion_reasons(row, trial.manifest, label, check_prediction=True)
    measurement = parse_utc(row["timestamp"], "measurement timestamp")
    decision, decision_status = _decision_time(row["decision_timestamp"], measurement)
    return Sample(
        row, valid, flag and not reasons, _category(valid, ready, reasons),
        {key: _number(row[key], key) for key in STAGES},
        {key: _workload(row[key], key) for key in WORKLOADS}, measurement, decision,
        decision_status, "MODEL_UNAVAILABLE" not in reasons, ready,
    )


def _decision_time(raw: str, measurement: datetime) -> tuple[datetime | None, str]:
    if not raw:
        return None, "MISSING"
    try:
        decision = parse_utc(raw, "decision_timestamp")
    except ValueError:
        return None, "INVALID"
    return (decision, "VALID") if decision >= measurement else (None, "INVALID")


def ground_truth_status(intervals: list[Interval]) -> str:
    if not intervals:
        return "REFERENCE_UNAVAILABLE"
    if any(event.label == 1 for event in intervals):
        return "AVAILABLE"
    if any(event.label is None for event in intervals):
        return "INVALID_GROUND_TRUTH"
    return "NO_ANOMALY_EVENT"


def performance_group_id(manifest: dict, classification_group: str) -> str:
    os_name = manifest.get("os")
    hardware = manifest.get("hardware_platform")
    key = [classification_group, os_name, hardware, None if os_name and hardware else manifest["trial_id"]]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def _read_trial(path: Path, manifest: dict, *, operational_crossing: bool, revision: int = 1) -> Trial:
    classification_group, config = compatibility_group(manifest)
    performance_group = performance_group_id(manifest, classification_group)
    trial = Trial(path, manifest, classification_group, performance_group, config)
    trial.exclusion = trial_input_issue(path, manifest, require_raw=True, revision=revision)
    if trial.exclusion:
        return trial
    trial.target = _number(manifest.get("sampling_interval_seconds"), "sampling_interval_seconds")
    if trial.target is None or trial.target < 1e-6:
        raise ValueError("sampling_interval_seconds must be at least one microsecond")

    intervals = []
    event_path, _, _ = label_paths(path, revision)
    if not event_path.is_file():
        trial.event_status = "REFERENCE_UNAVAILABLE"
    else:
        try:
            intervals = read_trial_intervals(path, manifest, revision)
        except (OSError, ValueError, csv.Error) as exc:
            trial.event_status = "INVALID_EVENT"
            trial.event_error = str(exc)
    valid_ledger = trial.event_status is None
    events = [event for event in intervals if event.label != 0]
    if valid_ledger:
        trial.event_status = ground_truth_status(intervals)

    by_event = defaultdict(list)
    try:
        for row, event in match_sample_intervals(_rows(path, revision), path, manifest, intervals=intervals):
            sample = _sample(row, trial, event, valid_ledger)
            trial.samples.append(sample)
            if event is not None and event.label != 0:
                by_event[event.event_id].append(sample)
    except IncompleteTrial as exc:
        trial.exclusion = str(exc)
        return trial
    if len(trial.samples) != manifest["sample_count"]:
        trial.exclusion = "SAMPLE_COUNT_MISMATCH"
        return trial

    for event in events:
        _evaluate_event(trial, event, by_event[event.event_id], operational_crossing)
    if trial.event_status == "INVALID_EVENT":
        trial.warnings.append({**trial.identity(), "status": "INVALID_EVENT", "crossing_basis": "UNAVAILABLE"})
    trial.sampling = _sampling(trial)
    if manifest["experiment_schema_version"] == EXPERIMENT_SCHEMA_VERSION:
        trial.timing = [
            {**trial.identity(), "sample_index": index, "measurement_timestamp": _stamp(trial.samples[index].measurement),
             "timing_eligible": timing["deadline_missed"] is not None, **timing}
            for index, timing in read_cycle_timing(path, manifest).items()
        ]
    return trial


def _seconds(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds()


def _stamp(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _threshold_crossing(trial: Trial, event: Interval, samples: list[Sample]) -> tuple[datetime | None, bool]:
    channels = {"CO": ("co_ppm",), "CO2": ("co2_ppm",), "BOTH": ("co_ppm", "co2_ppm")}
    limits = {
        "co_ppm": _number(trial.manifest.get("co_threshold_ppm"), "co_threshold_ppm"),
        "co2_ppm": _number(trial.manifest.get("co2_threshold_ppm"), "co2_threshold_ppm"),
    }
    observed = False
    for sample in samples:
        if not sample.valid:
            continue
        for gas in channels[event.affected_gas]:
            ppm = _number(sample.row[gas], gas)
            if ppm is not None and limits[gas] is not None:
                observed = True
                if ppm >= limits[gas]:
                    return sample.measurement, observed
    return None, observed


def _event_detection(
    trial: Trial, event: Interval, samples: list[Sample], identity: dict, channel: str,
) -> dict:
    if_channel = channel == "IF"
    availability_counts = Counter(sample.model_available for sample in samples)
    available, unavailable = availability_counts[True], availability_counts[False]
    if available and unavailable:
        availability = "MIXED"
    elif not available and (unavailable or trial.manifest.get("model_status") != "READY"):
        availability = "UNAVAILABLE"
    else:
        availability = "AVAILABLE" if available else "NO_OBSERVATIONS"

    cadence = timedelta(seconds=trial.target)
    whole_slots, remainder = divmod(event.end - event.start, cadence)
    expected = whole_slots + bool(remainder)
    candidates = []
    slots = set()
    decisions = Counter()
    if event.label == 1:
        for sample in samples:
            if if_channel:
                eligible = sample.if_eligible
                positive = sample.row["if_prediction"] == "-1"
            else:
                eligible = sample.valid and sample.row["safety_status"] in OPERATIONAL_STATUSES
                positive = sample.row["safety_status"] in POSITIVE_WARNINGS
            if not eligible:
                continue
            if sample.decision is None:
                decisions[sample.decision_status] += 1
            elif not event.start <= sample.decision < event.end:
                decisions["OUTSIDE"] += 1
            else:
                slots.add((sample.measurement - event.start) // cadence)
                if positive:
                    candidates.append(sample.decision)

    first = min(candidates, default=None)
    coverage = len(slots) / expected
    if event.label != 1:
        status = "INVALID_GROUND_TRUTH"
    elif first is not None:
        status = "DETECTED"
    elif if_channel and availability == "UNAVAILABLE":
        status = "MODEL_UNAVAILABLE"
    elif (len(slots) >= EVENT_ELIGIBILITY["minimum_covered_slots_for_miss"]
          and coverage >= EVENT_ELIGIBILITY["minimum_coverage_for_miss"]):
        status = "MISSED"
    else:
        status = "INSUFFICIENT_DATA"
    valid_ground_truth = event.label == 1
    return {
        **identity, "evaluation_type": channel, "status": status, "event_eligible": status in ("DETECTED", "MISSED"),
        "detection_time": _stamp(first), "detection_latency_s": _seconds(first, event.start) if first is not None else None,
        "event_sample_count": len(samples), "model_availability": availability,
        "model_available_samples": available, "model_unavailable_samples": unavailable,
        "invalid_sensor_samples": sum(not sample.valid for sample in samples),
        "warm_up_samples": sum(sample.valid and not sample.feature_ready for sample in samples),
        "invalid_prediction_samples": sum(
            sample.valid and sample.feature_ready and sample.model_available and sample.row["if_prediction"] not in ("-1", "1", "+1")
            for sample in samples
        ) if if_channel else None,
        "expected_slots": expected if valid_ground_truth else None, "covered_slots": len(slots) if valid_ground_truth else None,
        "decision_coverage": coverage if valid_ground_truth else None,
        "valid_inference_coverage": coverage if if_channel and valid_ground_truth else None,
        "missing_decision_count": decisions["MISSING"], "invalid_decision_count": decisions["INVALID"],
        "outside_event_decision_count": decisions["OUTSIDE"],
    }


def _evaluate_event(trial: Trial, event: Interval, samples: list[Sample], operational_crossing: bool) -> None:
    onset, end = event.start, event.end
    identity = {
        **trial.identity(), "event_id": event.event_id, "label_source": event.source,
        "affected_gas": event.affected_gas,
        "time_basis": "SYNCHRONIZED_UTC",
        "event_onset": _stamp(onset), "event_end": _stamp(end),
    }
    for name in CHANNELS:
        trial.detections.append(_event_detection(trial, event, samples, identity, name))
    if event.label != 1:
        trial.warnings.append({**identity, "crossing_basis": "UNAVAILABLE", "status": "INVALID_GROUND_TRUTH"})
        return

    if event.reference_crossing is not None:
        crossing, observed, basis = event.reference_crossing, True, "REFERENCE_CROSSING"
    elif operational_crossing:
        crossing, observed = _threshold_crossing(trial, event, samples)
        basis = "OPERATIONAL_CROSSING"
    else:
        crossing, observed, basis = None, False, "REFERENCE_CROSSING"
    warnings = [sample for sample in samples if sample.valid and sample.row["safety_status"] == WarningStatus.EARLY_WARNING.value]
    decisions = Counter(sample.decision_status for sample in warnings)
    first = min((sample.decision for sample in warnings if crossing is not None and sample.decision is not None
                 and onset <= sample.decision < crossing), default=None)
    if crossing is None:
        status = "NO_THRESHOLD_CROSSING" if observed else "REFERENCE_UNAVAILABLE"
    elif first is not None:
        status = "EARLY_WARNING_AVAILABLE"
    elif crossing > onset and (
        any(sample.measurement < crossing and sample.decision is None for sample in warnings)
        or not any(sample.valid and sample.row["safety_status"] in OPERATIONAL_STATUSES
                   and sample.decision is not None and onset <= sample.decision < crossing for sample in samples)
    ):
        status = "INSUFFICIENT_DECISION_DATA"
    else:
        status = "NO_EARLY_WARNING"
    trial.warnings.append({
        **identity, "crossing_basis": basis, "status": status, "threshold_crossing_time": _stamp(crossing),
        "first_early_warning_time": _stamp(first),
        "early_warning_lead_time_s": _seconds(crossing, first) if first is not None else None,
        "missing_decision_count": decisions["MISSING"], "invalid_decision_count": decisions["INVALID"],
    })


def _sampling(trial: Trial) -> dict[str, list[float]]:
    series = {name: [] for name in SAMPLING_SERIES}
    previous = previous_observed = None
    for sample in trial.samples:
        start = _number(sample.row["cycle_start_monotonic"], "cycle_start_monotonic")
        end = _number(sample.row["cycle_end_monotonic"], "cycle_end_monotonic")
        if start is not None:
            if previous_observed is not None and start <= previous_observed:
                raise ValueError("cycle_start_monotonic must be strictly increasing in one trial")
            if previous is not None:
                interval = start - previous
                series["interval_s"].append(interval)
                series["jitter_s"].append(interval - trial.target)
            previous_observed = start
        previous = start
        if start is not None and end is not None:
            if end < start:
                raise ValueError("cycle_end_monotonic precedes cycle_start_monotonic")
            series["acquisition_duration_ms"].append((end - start) * 1000)
        total = sample.durations["processing_total_ms"]
        if total is not None:
            series["processing_duration_ms"].append(total)
    return series


def _groups(trials: list[Trial], scope: str):
    groups = defaultdict(list)
    for trial in trials:
        if trial.exclusion:
            continue
        if scope == "trial":
            key = (trial.manifest["trial_id"],)
        elif scope == "scenario":
            key = (trial.performance_group, effective_scenario(trial.manifest))
        else:
            key = (trial.performance_group,)
        groups[key].append(trial)
    for _, members in sorted(groups.items()):
        identity = {**members[0].identity(), "scope": scope, "trial_count": len(members)}
        if scope != "trial":
            identity["trial_id"] = None
        if scope == "overall":
            identity["scenario_id"] = None
        yield identity, members


def _temporal_summaries(identity: dict, trials: list[Trial]) -> tuple[list[dict], list[dict]]:
    status_counts = Counter(trial.event_status for trial in trials)
    audit = {
        "invalid_event_trials": status_counts["INVALID_EVENT"],
        "reference_unavailable_trials": status_counts["REFERENCE_UNAVAILABLE"],
        "no_anomaly_event_trials": status_counts["NO_ANOMALY_EVENT"],
    }
    detection_summary = []
    for channel in CHANNELS:
        rows = [row for trial in trials for row in trial.detections if row["evaluation_type"] == channel]
        statuses = Counter(row["status"] for row in rows)
        detected, missed = statuses["DETECTED"], statuses["MISSED"]
        eligible = detected + missed
        values = [row["detection_latency_s"] for row in rows if row["status"] == "DETECTED"]
        expected = sum(row["expected_slots"] or 0 for row in rows)
        covered = sum(row["covered_slots"] or 0 for row in rows)
        coverage = _ratio(covered, expected)
        detection_summary.append({
            **identity, **audit, "evaluation_type": channel, "event_count": len(rows),
            "total_ground_truth_events": len(rows), "eligible_events": eligible, "detected_events": detected,
            "missed_events": missed, "model_unavailable_events": statuses["MODEL_UNAVAILABLE"],
            "mixed_model_availability_events": sum(row["model_availability"] == "MIXED" for row in rows),
            "insufficient_data_events": statuses["INSUFFICIENT_DATA"],
            "invalid_ground_truth_events": statuses["INVALID_GROUND_TRUTH"],
            "event_detection_rate": _ratio(detected, eligible), "missed_event_rate": _ratio(missed, eligible),
            "expected_slots": expected, "covered_slots": covered, "decision_coverage": coverage,
            "valid_inference_coverage": coverage if channel == "IF" else None,
            **{key: sum(row[key] for row in rows) for key in (
                "missing_decision_count", "invalid_decision_count", "outside_event_decision_count",
            )}, **_stats(values),
        })
    warning_summary = []
    warnings = [row for trial in trials for row in trial.warnings
                if row["status"] not in ("INVALID_EVENT", "INVALID_GROUND_TRUTH")]
    bases = sorted({row["crossing_basis"] for row in warnings}) or ["UNAVAILABLE"]
    for basis in bases:
        rows = [row for row in warnings if row["crossing_basis"] == basis]
        statuses = Counter(row["status"] for row in rows)
        eligible = statuses["EARLY_WARNING_AVAILABLE"] + statuses["NO_EARLY_WARNING"]
        crossing_count = eligible + statuses["INSUFFICIENT_DECISION_DATA"]
        values = [row["early_warning_lead_time_s"] for row in rows if row["early_warning_lead_time_s"] is not None]
        warning_summary.append({
            **identity, **audit, "event_count": len(rows), "crossing_basis": basis,
            "threshold_crossing_events": crossing_count, "early_warning_events": len(values),
            "no_early_warning_events": statuses["NO_EARLY_WARNING"],
            "no_threshold_crossing_events": statuses["NO_THRESHOLD_CROSSING"],
            "reference_unavailable_events": statuses["REFERENCE_UNAVAILABLE"],
            "insufficient_decision_events": statuses["INSUFFICIENT_DECISION_DATA"],
            "early_warning_rate": _ratio(len(values), eligible),
            "missing_decision_count": sum(row["missing_decision_count"] for row in rows),
            "invalid_decision_count": sum(row["invalid_decision_count"] for row in rows), **_stats(values),
        })
    return detection_summary, warning_summary


def _computation_summary(identity: dict, trials: list[Trial]) -> list[dict]:
    by_category = defaultdict(list)
    for trial in trials:
        for sample in trial.samples:
            by_category[sample.category].append(sample)
    output = []
    for category in CATEGORIES:
        samples = by_category[category]
        for stage in STAGES:
            observed = [sample for sample in samples if sample.durations[stage] is not None]
            values = [sample.durations[stage] for sample in observed]
            row = {
                **identity, "category": category, "stage": stage, "sample_count": len(samples),
                "excluded_missing_count": len(samples) - len(observed), **_stats(values),
            }
            if stage in ("inference_ms", "processing_total_ms"):
                for workload in WORKLOADS:
                    pairs = [(sample.workload[workload], sample.durations[stage]) for sample in observed
                             if sample.workload[workload] is not None]
                    coefficient = None
                    if len(pairs) > 1:
                        predictor, duration = zip(*pairs)
                        if len(set(predictor)) > 1 and len(set(duration)) > 1:
                            coefficient = statistics.correlation(predictor, duration)
                    row.update({f"{workload}_pair_count": len(pairs), f"{workload}_pearson_r": coefficient})
            output.append(row)
    return output


def _sampling_summary(identity: dict, trials: list[Trial]) -> dict:
    measured = [entry for trial in trials for entry in trial.timing]
    eligible = [entry for entry in measured if entry["timing_eligible"]]
    missed = [entry for entry in eligible if entry["deadline_missed"]]
    audited_slots = [entry["skipped_sampling_slots"] for entry in measured if entry["skipped_sampling_slots"] is not None]
    recorded = sum(len(trial.samples) for trial in trials)
    instrumented = trials[0].manifest["experiment_schema_version"] == EXPERIMENT_SCHEMA_VERSION
    row = {
        **identity, "target_interval_s": trials[0].target,
        "total_samples": recorded, "total_recorded_cycles": recorded,
        "timing_ledger_records": len(measured), "timing_eligible_cycles": len(eligible), "deadline_observations": len(eligible),
        "timing_coverage": _ratio(len(eligible), recorded) if instrumented else None,
        "deadline_met_count": len(eligible) - len(missed) if eligible else None,
        "deadline_missed_count": len(missed) if eligible else None,
        "deadline_miss_rate": _ratio(len(missed), len(eligible)),
        "skipped_sampling_slots": sum(audited_slots) if audited_slots else None,
        "slot_audit_observations": len(audited_slots),
        "cycle_timing_status": ("LEGACY_UNAVAILABLE" if not instrumented else "NO_ELIGIBLE_CYCLES" if not eligible
                                else "COMPLETE" if len(eligible) == recorded else "PARTIAL"),
    }
    series = {name: [value for trial in trials for value in trial.sampling[name]] for name in SAMPLING_SERIES}
    series.update({name: [entry[name] for entry in eligible] for name in DIRECT_SERIES})
    series["missed_deadline_lateness_ms"] = [entry["deadline_lateness_ms"] for entry in missed]
    intervals = series["interval_s"]
    deviations = series["jitter_s"]
    possible = sum(max(len(trial.samples) - 1, 0) for trial in trials)
    overruns = sum(value > 0 for value in deviations)
    row.update(
        sampling_basis="SENSOR_CYCLE_START_MONOTONIC", possible_intervals=possible,
        excluded_intervals=possible - len(intervals), effective_frequency_hz=_ratio(len(intervals), sum(intervals)),
        mean_absolute_jitter_s=statistics.mean(map(abs, deviations)) if deviations else None,
        observed_overruns=overruns, observed_overrun_rate=_ratio(overruns, len(intervals)),
        acquisition_duration_excluded_count=row["total_samples"] - len(series["acquisition_duration_ms"]),
        processing_duration_excluded_count=row["total_samples"] - len(series["processing_duration_ms"]),
    )
    for name, values in series.items():
        row.update({f"{name}_{key}": value for key, value in _stats(values).items()})
    return row


def evaluate_performance(
    trial_dirs: list[Path], output_dir: Path, *, operational_crossing: bool = False, label_revision: int = 1,
) -> Path:
    if not trial_dirs:
        raise ValueError("Provide at least one trial directory")
    trials = []
    seen = set()
    inputs = {}
    for path in trial_dirs:
        try:
            manifest = read_trial_manifest(path)
            key = manifest["trial_id"].casefold()
            if key in seen:
                raise ValueError(f"Duplicate trial_id: {manifest['trial_id']}")
            seen.add(key)
            inputs[manifest["trial_id"]] = evaluation_input(path, manifest, label_revision)
            trials.append(_read_trial(path, manifest, operational_crossing=operational_crossing, revision=label_revision))
        except (OSError, ValueError, csv.Error) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    detections = [row for trial in trials if not trial.exclusion for row in trial.detections]
    warnings = [row for trial in trials if not trial.exclusion for row in trial.warnings]
    summaries, warning_summaries, sampling = [], [], []
    computation = {"trial": [], "scenario": [], "overall": []}
    for scope, records in computation.items():
        for identity, members in _groups(trials, scope):
            latency_rows, warning_rows = _temporal_summaries(identity, members)
            summaries.extend(latency_rows)
            warning_summaries.extend(warning_rows)
            records.extend(_computation_summary(identity, members))
            sampling.append(_sampling_summary(identity, members))

    output_dir.mkdir(parents=True, exist_ok=False)
    files = (
        ("detection_latency_per_event.csv", DETECTION_FIELDS, detections),
        ("detection_latency_summary.csv", DETECTION_SUMMARY_FIELDS, summaries),
        ("early_warning_per_event.csv", WARNING_FIELDS, warnings),
        ("early_warning_summary.csv", WARNING_SUMMARY_FIELDS, warning_summaries),
        ("computation_time_per_trial.csv", COMPUTATION_FIELDS, computation["trial"]),
        ("computation_time_per_scenario.csv", COMPUTATION_FIELDS, computation["scenario"]),
        ("computation_time_overall.csv", COMPUTATION_FIELDS, computation["overall"]),
        ("sampling_performance.csv", SAMPLING_FIELDS, sampling),
        ("deadline_cycles.csv", DEADLINE_CYCLE_FIELDS, [entry for trial in trials if not trial.exclusion for entry in trial.timing]),
    )
    for filename, fields, rows in files:
        write_evaluation_csv(output_dir / filename, fields, rows)
    summary = {
        "performance_schema_version": PERFORMANCE_SCHEMA_VERSION,
        "units": {"event_time_difference": "seconds", "computation": "milliseconds", "sampling": "seconds"},
        "definitions": {
            "detection_latency": "first eligible positive decision within the associated event minus onset",
            "event_detection_rate": "detected events / eligible events for the channel",
            "missed_event_rate": "missed events / eligible events for the channel",
            "early_warning_lead_time": "crossing minus first event EARLY WARNING strictly before crossing",
            "early_warning_rate": "events with early warning / crossing events with a conclusive warning outcome, by basis",
            "sample_interval": "difference between adjacent observed SENSOR cycle start monotonic timestamps",
            "sampling_jitter": "observed interval minus target interval",
            "effective_frequency": "number of observed intervals / sum of observed intervals",
            "observed_overrun_rate": "intervals greater than target / observed intervals",
            "timing_coverage": "timing-eligible cycles / recorded cycles in instrumented trials",
            "deadline_lateness_ms": "max(0, actual completion minus scheduled deadline); aggregate all eligible cycles or misses only",
            "cycle_execution_ms": "actual cycle finish minus actual cycle start, excluding idle and timing ledger append",
            "schedule_start_delay_ms": "actual cycle start minus scheduled release; signed",
            "acquisition_time_ms": "sensor acquisition finish minus actual cycle start",
        },
        "statistics": {"standard_deviation": "sample, ddof=1", "p95": "linear interpolation",
                       "workload_correlation": "Pearson on nonmissing pairs with variation"},
        "event_eligibility": EVENT_ELIGIBILITY,
        "sensor_operational_crossing_enabled": operational_crossing,
        "deadline_available": any(entry["timing_eligible"] for trial in trials if not trial.exclusion for entry in trial.timing),
        "cycle_timing": TIMING_POLICY,
        "included_trial_count": sum(trial.exclusion is None for trial in trials),
        "trials": [{
            **trial.identity(), "input_directory": str(trial.path),
            "trial_status": trial.manifest.get("trial_status"), "sample_count": trial.manifest.get("sample_count"),
            "included": trial.exclusion is None, "exclusion_reason": trial.exclusion,
            "event_status": trial.event_status, "event_error": trial.event_error,
            "configuration": trial.configuration,
            "input_provenance": inputs[trial.manifest["trial_id"]],
            "cycle_timing": trial.manifest.get("cycle_timing"),
        } for trial in trials],
        "detection_overall": [row for row in summaries if row["scope"] == "overall"],
        "early_warning_overall": [row for row in warning_summaries if row["scope"] == "overall"],
        "sampling_overall": [row for row in sampling if row["scope"] == "overall"],
    }
    with (output_dir / "performance_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    verify_evaluation_inputs(trial_dirs, inputs, label_revision)
    seal_evaluation(output_dir, "performance", {
        "label_revision": label_revision, "operational_crossing": operational_crossing,
        "performance_schema_version": PERFORMANCE_SCHEMA_VERSION, "event_eligibility": EVENT_ELIGIBILITY,
        "cycle_timing": TIMING_POLICY,
        "groups": {trial.performance_group: trial.configuration for trial in trials},
        "definitions": summary["definitions"], "statistics": summary["statistics"],
    }, inputs)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for performance reports")
    parser.add_argument("--operational-crossing", action="store_true", help="Allow raw SENSOR crossing when reference is absent")
    parser.add_argument("--label-revision", type=int, default=1)
    args = parser.parse_args()
    try:
        output = evaluate_performance(args.trial_dirs, args.output_dir, operational_crossing=args.operational_crossing,
                                      label_revision=args.label_revision)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(output)


if __name__ == "__main__":
    main()
