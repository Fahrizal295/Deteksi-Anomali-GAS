import csv
import json
from datetime import datetime, timedelta, timezone

import pytest

from src.experiment_logging import EXPERIMENT_FIELDS
from src.ground_truth import EVENT_FIELDS, LABEL_FIELDS, label_trial
from src.performance_evaluation import EVENT_ELIGIBILITY, evaluate_performance, main
from src.provenance import verify_evaluation


EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)
MODEL_A = "a" * 64
MODEL_B = "b" * 64


def stamp(offset):
    return (EPOCH + timedelta(seconds=offset)).isoformat()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path, **criteria):
    with path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if all(row[key] == value for key, value in criteria.items())]


def event(event_id, start, end, *, crossing=None, label="REFERENCE_EVENT"):
    return {
        "event_id": event_id, "event_start_utc": stamp(start), "event_end_utc": stamp(end),
        "affected_gas": "CO2" if label == "REFERENCE_EVENT" else "NONE", "label_source": label,
        "reference_crossing_utc": stamp(crossing) if crossing is not None else None,
        "notes": "Simulated independent UTC reference for a software fixture",
    }


@pytest.fixture
def make_trial(tmp_path):
    def create(
        trial_id, rows, *, events=(), source="SENSOR", scenario="S2", model_hash=MODEL_A,
        os_name="Windows", hardware="AMD64", interval=1, model_status="READY",
    ):
        path = tmp_path / trial_id
        path.mkdir()
        manifest = {
            "experiment_schema_version": "1.0", "trial_id": trial_id, "scenario_id": scenario,
            "source": source, "trial_status": "COMPLETED", "sample_count": len(rows),
            "end_timestamp_utc": stamp(len(rows) * interval + 1), "model_sha256": model_hash,
            "model_status": model_status, "model_type": "IsolationForest",
            "isolation_forest_config": {"n_estimators": 100}, "model_feature_names": ["co_ma", "co2_ma"],
            "sampling_interval_seconds": interval, "moving_average_window": 5,
            "co_threshold_ppm": 35.0, "co2_threshold_ppm": 1000.0,
            "os": os_name, "hardware_platform": hardware,
        }
        (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        write_csv(path / "samples.csv", EXPERIMENT_FIELDS, [
            {
                "trial_id": trial_id, "scenario_id": scenario, "source": source, "sample_index": index,
                "timestamp": stamp(index * interval), "decision_timestamp": stamp(index * interval + 0.2),
                "valid": True, "feature_ready": True, "model_status": model_status, "if_prediction": 1,
                "safety_status": "NORMAL", "co_ppm": 8, "co2_ppm": 450,
                "cycle_start_monotonic": 100 + index * interval,
                "cycle_end_monotonic": 100 + index * interval + 0.1,
                "preprocessing_ms": 1, "inference_ms": 2, "status_ms": 0.1, "processing_total_ms": 4,
                "history_size": index + 1, "inference_ready_rows": index + 1,
                **changes,
            }
            for index, changes in enumerate(rows)
        ])
        write_csv(path / "trial_events.csv", EVENT_FIELDS, [{**row, "trial_id": trial_id} for row in events])
        label_trial(path)
        return path
    return create


def test_sensor_detection_and_reference_lead_time_use_event_and_decision_times(tmp_path, make_trial):
    rows = [{} for _ in range(9)]
    rows[0].update(if_prediction=-1, safety_status="EARLY WARNING")
    rows[1].update(if_prediction=-1, safety_status="EARLY WARNING", decision_timestamp=stamp(2.1))
    rows[2].update(if_prediction=-1, decision_timestamp=stamp(2.4))
    rows[3].update(safety_status="EARLY WARNING", decision_timestamp=stamp(3.25))
    rows[7].update(if_prediction=-1, safety_status="EARLY WARNING", decision_timestamp=stamp(8))
    trial = make_trial("sensor-utc", rows, events=[
        event("normal", 0, 2, label="REFERENCE_NORMAL"), event("one", 2, 5, crossing=4),
        event("two", 6, 8, crossing=7.5),
    ])
    out = evaluate_performance([trial], tmp_path / "performance", operational_crossing=True)
    detection = read_csv(out / "detection_latency_per_event.csv")
    assert [row["status"] for row in detection] == ["DETECTED", "DETECTED", "INSUFFICIENT_DATA", "INSUFFICIENT_DATA"]
    assert [row["time_basis"] for row in detection] == ["SYNCHRONIZED_UTC"] * 4
    assert [row["detection_latency_s"] for row in detection] == ["0.4", "1.25", "", ""]
    warning = read_csv(out / "early_warning_per_event.csv")
    assert [row["status"] for row in warning] == ["EARLY_WARNING_AVAILABLE", "NO_EARLY_WARNING"]
    assert [row["crossing_basis"] for row in warning] == ["REFERENCE_CROSSING"] * 2
    assert [row["early_warning_lead_time_s"] for row in warning] == ["0.75", ""]
    summaries = read_csv(out / "detection_latency_summary.csv", evaluation_type="IF")
    assert {row["scope"] for row in summaries} == {"trial", "scenario", "overall"}
    assert all((row["event_count"], row["detected_events"], row["missed_events"], row["event_detection_rate"])
               == ("2", "1", "0", "1.0") for row in summaries)
    warning_summary, = read_csv(out / "early_warning_summary.csv", scope="overall")
    assert (warning_summary["threshold_crossing_events"], warning_summary["early_warning_rate"]) == ("2", "0.5")


def test_detection_at_onset_is_eligible_but_warning_at_crossing_is_not_early(tmp_path, make_trial):
    trial = make_trial("at-onset", [
        {}, {"if_prediction": -1, "safety_status": "EARLY WARNING", "decision_timestamp": stamp(1)},
    ], events=[event("one", 1, 3, crossing=1)])
    out = evaluate_performance([trial], tmp_path / "performance")
    assert all(row["detection_latency_s"] == "0.0" for row in read_csv(out / "detection_latency_per_event.csv"))
    warning, = read_csv(out / "early_warning_per_event.csv")
    assert warning["status"] == "NO_EARLY_WARNING"
    assert warning["early_warning_lead_time_s"] == ""


@pytest.mark.parametrize(("changes", "model_status", "expected", "audit_key", "audit_value"), [
    ({}, "READY", "MISSED", "covered_slots", "5"),
    ({}, "MODEL_UNAVAILABLE", "MODEL_UNAVAILABLE", "model_unavailable_samples", "5"),
    ({"feature_ready": False}, "READY", "INSUFFICIENT_DATA", "warm_up_samples", "5"),
    ({"valid": False}, "READY", "INSUFFICIENT_DATA", "invalid_sensor_samples", "5"),
    ({"if_prediction": ""}, "READY", "INSUFFICIENT_DATA", "invalid_prediction_samples", "5"),
])
def test_if_status_and_operational_warning_are_independent(
    tmp_path, make_trial, changes, model_status, expected, audit_key, audit_value,
):
    rows = [{**changes} for _ in range(5)]
    rows[1]["safety_status"] = "THRESHOLD ALERT"
    rows[1]["co2_ppm"] = 1050
    trial = make_trial("status", rows, model_status=model_status, events=[event("one", 0, 5)])
    out = evaluate_performance([trial], tmp_path / "performance")
    isolation, operational = read_csv(out / "detection_latency_per_event.csv")
    assert (isolation["status"], isolation[audit_key], isolation["detection_latency_s"]) == (expected, audit_value, "")
    if expected != "MISSED":
        summary, = read_csv(out / "detection_latency_summary.csv", scope="overall", evaluation_type="IF")
        assert (summary["eligible_events"], summary["event_detection_rate"], summary["missed_event_rate"]) == ("0", "", "")
    if "valid" not in changes:
        assert (operational["status"], operational["detection_latency_s"]) == ("DETECTED", "1.2")


@pytest.mark.parametrize(("available_count", "expected"), [(1, "INSUFFICIENT_DATA"), (4, "MISSED")])
def test_mixed_availability_is_audited_and_requires_coverage(tmp_path, make_trial, available_count, expected):
    rows = [{} for _ in range(available_count)] + [{"model_status": "MODEL_UNAVAILABLE"}] * (5 - available_count)
    trial = make_trial("mixed", rows, events=[event("one", 0, 5)])
    out = evaluate_performance([trial], tmp_path / "performance")
    result, = read_csv(out / "detection_latency_per_event.csv", evaluation_type="IF")
    assert result["status"] == expected
    assert result["model_availability"] == "MIXED"
    assert int(result["model_available_samples"]) == available_count
    assert int(result["model_unavailable_samples"]) == 5 - available_count
    assert float(result["valid_inference_coverage"]) == available_count / 5


def test_clustered_predictions_do_not_fill_missing_slots(tmp_path, make_trial):
    rows = [{"timestamp": stamp(measured), "decision_timestamp": stamp(measured + 0.01)}
            for measured in (0, 0.1, 0.2, 0.3, 4)]
    trial = make_trial("clustered", rows, events=[event("one", 0, 5)])
    out = evaluate_performance([trial], tmp_path / "performance")
    row, = read_csv(out / "detection_latency_per_event.csv", evaluation_type="IF")
    assert (row["status"], row["expected_slots"], row["covered_slots"], row["valid_inference_coverage"]) == (
        "INSUFFICIENT_DATA", "5", "2", "0.4",
    )


def test_missing_invalid_and_late_decisions_are_audited(tmp_path, make_trial):
    rows = [
        {"decision_timestamp": "", "if_prediction": -1, "safety_status": "EARLY WARNING"},
        {"decision_timestamp": "2025-01-01T00:00:01", "if_prediction": -1},
        {"decision_timestamp": stamp(1.9)},
        {"decision_timestamp": stamp(5), "if_prediction": -1},
        {},
    ]
    trial = make_trial("timing", rows, events=[event("one", 0, 5, crossing=2)])
    out = evaluate_performance([trial], tmp_path / "performance")
    row, = read_csv(out / "detection_latency_per_event.csv", evaluation_type="IF")
    assert (row["status"], row["missing_decision_count"], row["invalid_decision_count"],
            row["outside_event_decision_count"]) == ("INSUFFICIENT_DATA", "1", "2", "1")
    warning, = read_csv(out / "early_warning_per_event.csv")
    assert (warning["status"], warning["early_warning_lead_time_s"]) == ("INSUFFICIENT_DECISION_DATA", "")


def test_ambiguous_ground_truth_excluded_from_both_channels(tmp_path, make_trial):
    trial = make_trial("ambiguous", [{"if_prediction": -1}, {}], events=[
        event("unknown", 0, 2, label="REFERENCE_AMBIGUOUS"),
    ])
    out = evaluate_performance([trial], tmp_path / "performance")
    events = read_csv(out / "detection_latency_per_event.csv")
    assert len(events) == 2
    assert all((row["status"], row["detection_latency_s"], row["decision_coverage"]) ==
               ("INVALID_GROUND_TRUTH", "", "") for row in events)
    summary, = read_csv(out / "detection_latency_summary.csv", scope="overall", evaluation_type="IF")
    assert (summary["total_ground_truth_events"], summary["invalid_ground_truth_events"],
            summary["eligible_events"], summary["event_detection_rate"]) == ("1", "1", "0", "")


def test_latency_aggregation_and_versioned_provenance(tmp_path, make_trial):
    rows = [{} for _ in range(10)]
    rows[1] = {"if_prediction": -1, "decision_timestamp": stamp(1.5)}
    rows[3] = {"if_prediction": -1, "decision_timestamp": stamp(3.25)}
    trial = make_trial("aggregate", rows, events=[
        event("early", 0, 2), event("later", 2, 4), event("miss", 4, 6),
        event("missing", 9, 12),
    ])
    out = evaluate_performance([trial], tmp_path / "performance")
    summary, = read_csv(out / "detection_latency_summary.csv", scope="overall", evaluation_type="IF")
    assert [int(summary[key]) for key in ("total_ground_truth_events", "eligible_events", "detected_events",
                                        "missed_events", "insufficient_data_events", "count")] == [4, 3, 2, 1, 1, 2]
    assert [float(summary[key]) for key in ("minimum", "maximum", "mean", "median", "standard_deviation", "p95")] == (
        pytest.approx([1.25, 1.5, 1.375, 1.375, 0.25 / 2**0.5, 1.4875])
    )
    assert float(summary["event_detection_rate"]) == pytest.approx(2 / 3)
    assert float(summary["missed_event_rate"]) == pytest.approx(1 / 3)
    provenance = verify_evaluation(out, "performance")
    assert provenance["evaluator_version"] == "1.3"
    assert provenance["configuration"]["event_eligibility"] == EVENT_ELIGIBILITY
    assert provenance["trials"][trial.name]["model_sha256"] == MODEL_A


def test_invalid_event_timestamps_do_not_define_an_event(tmp_path, make_trial):
    trial = make_trial("invalid-ledger-time", [{}, {}], events=[event("one", 0, 2)])
    (trial / "labeled_samples.csv.provenance.json").unlink()  # Legacy fixture without label seal.
    row = {**event("one", 0, 2), "trial_id": trial.name, "event_end_utc": stamp(0)}
    write_csv(trial / "trial_events.csv", EVENT_FIELDS, [row])
    out = evaluate_performance([trial], tmp_path / "performance")
    assert not read_csv(out / "detection_latency_per_event.csv")
    summary, = read_csv(out / "detection_latency_summary.csv", scope="overall", evaluation_type="IF")
    assert summary["invalid_event_trials"] == "1" and summary["event_detection_rate"] == ""


def test_reference_unavailable_and_operational_crossing_are_distinct(tmp_path, make_trial):
    trial = make_trial("raw-crossing", [
        {"co_ppm": 100}, {"safety_status": "EARLY WARNING"}, {"co2_ppm": 1001}, {}, {},
    ], events=[event("cross", 1, 3), event("no-cross", 3, 5)])
    independent = evaluate_performance([trial], tmp_path / "independent")
    assert [row["status"] for row in read_csv(independent / "early_warning_per_event.csv")] == [
        "REFERENCE_UNAVAILABLE", "REFERENCE_UNAVAILABLE",
    ]
    raw = evaluate_performance([trial], tmp_path / "raw", operational_crossing=True)
    cross, no_cross = read_csv(raw / "early_warning_per_event.csv")
    assert cross["status"] == "EARLY_WARNING_AVAILABLE"
    assert cross["crossing_basis"] == no_cross["crossing_basis"] == "OPERATIONAL_CROSSING"
    assert cross["early_warning_lead_time_s"] == "0.8"
    assert no_cross["status"] == "NO_THRESHOLD_CROSSING"
    assert no_cross["early_warning_lead_time_s"] == ""


def test_performance_rejects_non_sensor_manifest(tmp_path, make_trial):
    trial = make_trial("legacy-source", [{}])
    manifest = trial / "manifest.json"
    info = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**info, "source": "DUMMY"}), encoding="utf-8")
    output = tmp_path / "performance"
    with pytest.raises(ValueError, match="source SENSOR"):
        evaluate_performance([trial], output)
    assert not output.exists()


@pytest.mark.parametrize("bad_ledger", [False, True])
def test_event_unavailable_does_not_invent_latency_or_block_computation(tmp_path, make_trial, bad_ledger):
    trial = make_trial("ledger", [{}, {"if_prediction": -1}], events=[event("one", 1, 3)])
    (trial / "labeled_samples.csv.provenance.json").unlink()
    events = trial / "trial_events.csv"
    if bad_ledger:
        write_csv(events, EVENT_FIELDS, [
            {**event("one", 0, 3), "trial_id": trial.name}, {**event("two", 1, 3), "trial_id": trial.name},
        ])
    else:
        events.unlink()
    out = evaluate_performance([trial], tmp_path / "performance")
    assert read_csv(out / "detection_latency_per_event.csv") == []
    detection, = read_csv(out / "detection_latency_summary.csv", scope="trial", evaluation_type="IF")
    assert detection["event_count"] == "0" and detection["event_detection_rate"] == ""
    summary = json.loads((out / "performance_summary.json").read_text(encoding="utf-8"))
    assert summary["trials"][0]["event_status"] == ("INVALID_EVENT" if bad_ledger else "REFERENCE_UNAVAILABLE")
    if bad_ledger:
        warning, = read_csv(out / "early_warning_per_event.csv")
        assert warning["status"] == "INVALID_EVENT" and warning["event_id"] == ""
    computation, = read_csv(out / "computation_time_per_trial.csv", category="VALID_INFERENCE", stage="inference_ms")
    assert computation["count"] == "2"


def test_computation_statistics_category_coverage_and_workload(tmp_path, make_trial):
    trial = make_trial("compute", [
        {"feature_ready": False, "if_prediction": None, "inference_ms": None},
        {"inference_ms": 1, "processing_total_ms": 2},
        {"inference_ms": 2, "processing_total_ms": 4},
        {"inference_ms": 3, "processing_total_ms": 6},
        {"valid": False, "feature_ready": False, "if_prediction": None, "preprocessing_ms": None,
         "inference_ms": None, "status_ms": None},
        {"model_status": "MODEL_UNAVAILABLE", "if_prediction": None, "inference_ms": None},
    ])
    out = evaluate_performance([trial], tmp_path / "performance")
    records = out / "computation_time_per_trial.csv"
    valid, = read_csv(records, stage="inference_ms", category="VALID_INFERENCE")
    assert [float(valid[name]) for name in ("count", "minimum", "maximum", "mean", "median", "standard_deviation", "p95")] == [
        3, 1, 3, 2, 2, 1, 2.9,
    ]
    for workload in ("history_size", "inference_ready_rows"):
        assert valid[f"{workload}_pair_count"] == "3"
        assert float(valid[f"{workload}_pearson_r"]) == pytest.approx(1)
    for category in ("WARM_UP", "INVALID_SAMPLE", "MODEL_UNAVAILABLE"):
        skipped, = read_csv(records, stage="inference_ms", category=category)
        assert (skipped["count"], skipped["sample_count"], skipped["excluded_missing_count"]) == ("0", "1", "1")
        assert skipped["p95"] == ""
    invalid_total, = read_csv(records, stage="processing_total_ms", category="INVALID_SAMPLE")
    assert invalid_total["count"] == "1" and invalid_total["standard_deviation"] == ""


@pytest.mark.parametrize("bad", [-1, "nan", "inf", "-inf"])
def test_rejects_invalid_duration_before_creating_output(tmp_path, make_trial, bad):
    trial = make_trial("invalid-duration", [{"preprocessing_ms": bad}])
    out = tmp_path / "performance"
    with pytest.raises(ValueError, match="preprocessing_ms must be finite and nonnegative"):
        evaluate_performance([trial], out)
    assert not out.exists()


def test_sampling_intervals_and_overruns_from_monotonic_cycle_start(tmp_path, make_trial):
    starts = [100, 101, 102.4, None, 105.4, 106.2]
    trial = make_trial("sampling", [
        {"cycle_start_monotonic": start, "cycle_end_monotonic": start + 0.1 if start is not None else None}
        for start in starts
    ])
    out = evaluate_performance([trial], tmp_path / "performance")
    sensor, = read_csv(out / "sampling_performance.csv", scope="trial")
    assert sensor["sampling_basis"] == "SENSOR_CYCLE_START_MONOTONIC"
    assert (sensor["possible_intervals"], sensor["interval_s_count"], sensor["excluded_intervals"]) == ("5", "3", "2")
    assert sensor["observed_overruns"] == "1"
    assert float(sensor["observed_overrun_rate"]) == pytest.approx(1 / 3)
    assert float(sensor["effective_frequency_hz"]) == pytest.approx(3 / 3.2)
    assert float(sensor["mean_absolute_jitter_s"]) == pytest.approx(0.2)
    assert float(sensor["acquisition_duration_ms_mean"]) == pytest.approx(100)
    assert sensor["processing_duration_ms_mean"] == "4.0"
    assert sensor["deadline_observations"] == "0" and sensor["deadline_miss_rate"] == ""


def test_pooled_observations_separate_os_hardware_and_model(tmp_path, make_trial):
    trials = [
        make_trial("a", [{"inference_ms": 1}, {"inference_ms": 100}]),
        make_trial("b", [{"inference_ms": 2}]),
        make_trial("pi", [{"inference_ms": 80}], os_name="Linux", hardware="Raspberry Pi 4 Model B"),
        make_trial("linux-pc", [{}], os_name="Linux", hardware="AMD64"),
        make_trial("other-hash", [{}], model_hash=MODEL_B),
    ]
    out = evaluate_performance(trials, tmp_path / "performance")
    groups = read_csv(out / "computation_time_overall.csv", category="VALID_INFERENCE", stage="inference_ms")
    assert len(groups) == 4
    merged = next(row for row in groups if row["trial_count"] == "2")
    pi = next(row for row in groups if row["hardware_platform"] == "Raspberry Pi 4 Model B")
    assert merged["classification_group_id"] == pi["classification_group_id"]
    assert merged["performance_group_id"] != pi["performance_group_id"]
    assert merged["count"] == "3" and float(merged["p95"]) == pytest.approx(90.2)


def test_incomplete_trial_and_row_count_mismatch_are_reported(tmp_path, make_trial):
    complete = make_trial("good", [{}])
    failed = make_trial("failed", [{}])
    missing = make_trial("missing", [{}])
    short = make_trial("short", [{}])
    for legacy_trial in (failed, missing, short):
        (legacy_trial / "labeled_samples.csv.provenance.json").unlink()
    for trial, changes in ((failed, {"trial_status": "FAILED"}), (short, {"sample_count": 2})):
        path = trial / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")
    (missing / "samples.csv").unlink()
    out = evaluate_performance([complete, failed, missing, short], tmp_path / "performance")
    summary = json.loads((out / "performance_summary.json").read_text(encoding="utf-8"))
    assert summary["included_trial_count"] == 1
    assert {row["exclusion_reason"] for row in summary["trials"]} == {
        None, "TRIAL_FAILED", "MISSING_SAMPLES", "SAMPLE_COUNT_MISMATCH",
    }


def test_rejects_stale_labeled_measurements_without_creating_output(tmp_path, make_trial):
    trial = make_trial("stale", [{}])
    labeled = trial / "labeled_samples.csv"
    row, = read_csv(labeled)
    write_csv(labeled, EXPERIMENT_FIELDS + LABEL_FIELDS, [{**row, "processing_total_ms": "10"}])
    original = labeled.read_bytes()
    out = tmp_path / "performance"
    with pytest.raises(ValueError, match="SHA-256 mismatch for labeled_samples"):
        evaluate_performance([trial], out)
    assert not out.exists()
    assert labeled.read_bytes() == original


def test_cli_outputs_and_originals_are_protected(tmp_path, make_trial, monkeypatch):
    trial = make_trial("cli", [{}])
    original = {path.name: path.read_bytes() for path in trial.iterdir()}
    out = tmp_path / "performance"
    monkeypatch.setattr("sys.argv", ["performance_evaluation", str(trial), "--output-dir", str(out)])
    main()
    reports = {path.name: path.read_bytes() for path in out.iterdir()}
    assert set(reports) == {
        "detection_latency_per_event.csv", "detection_latency_summary.csv", "early_warning_per_event.csv",
        "early_warning_summary.csv", "computation_time_per_trial.csv", "computation_time_per_scenario.csv",
        "computation_time_overall.csv", "sampling_performance.csv", "deadline_cycles.csv", "performance_summary.json",
        "evaluation.provenance.json",
    }
    with pytest.raises(FileExistsError):
        evaluate_performance([trial], out)
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        evaluate_performance([trial, trial], tmp_path / "duplicate")
    assert {path.name: path.read_bytes() for path in out.iterdir()} == reports
    assert {path.name: path.read_bytes() for path in trial.iterdir()} == original
