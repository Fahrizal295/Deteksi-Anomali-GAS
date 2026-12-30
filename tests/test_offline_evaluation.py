import csv
import json
from datetime import datetime, timedelta, timezone

import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.experiment_logging import EXPERIMENT_FIELDS
from src.ground_truth import EVENT_FIELDS, LABEL_FIELDS, label_trial
from src.offline_evaluation import Counts, evaluate_trials, main


EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)
MODEL_A = "a" * 64
MODEL_B = "b" * 64


def timestamp(index):
    return (EPOCH + timedelta(seconds=index)).isoformat()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def make_trial(tmp_path):
    def create(
        trial_id, pairs=(), *, source="SENSOR", scenario="S1", status="COMPLETED",
        model_status="READY", model_hash=MODEL_A, changes=None, manifest_changes=None, directory=None,
    ):
        path = tmp_path / (directory or trial_id)
        path.mkdir()
        manifest = {
            "experiment_schema_version": "1.0", "trial_id": trial_id, "scenario_id": scenario,
            "source": source, "trial_status": status, "sample_count": len(pairs),
            "end_timestamp_utc": timestamp(len(pairs)), "model_sha256": model_hash,
            "model_status": model_status, "model_type": "IsolationForest",
            "isolation_forest_config": {"n_estimators": 100}, "model_feature_names": ["co_ma", "co2_ma"],
            "sampling_interval_seconds": 1, "moving_average_window": 5,
            "co_threshold_ppm": 35.0, "co2_threshold_ppm": 1000.0,
            **(manifest_changes or {}),
        }
        (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = []
        for index, (actual, pred) in enumerate(pairs):
            label_source = f"REFERENCE_{'EVENT' if actual else 'NORMAL'}" if actual is not None else ""
            rows.append({
                "trial_id": trial_id, "scenario_id": scenario, "source": source, "sample_index": index,
                "timestamp": timestamp(index), "valid": True, "feature_ready": True,
                "ground_truth": actual, "if_prediction": pred, "label_source": label_source,
                "event_id": f"fixture-{index}" if label_source else "",
                "evaluation_eligible": True, "model_status": model_status,
                "safety_status": "EARLY WARNING" if pred == -1 else "NORMAL",
                **(changes or {}).get(index, {}),
            })
        write_csv(path / "labeled_samples.csv", EXPERIMENT_FIELDS + LABEL_FIELDS, rows)
        return path
    return create


def test_known_confusion_and_metrics_match_sklearn():
    actual = [False] * 4 + [True] * 4
    predicted = [False, False, False, True, False, False, True, True]
    counts = Counts.from_predictions(actual, predicted)
    assert counts.items() == (3, 1, 2, 2)
    assert counts.items() == tuple(confusion_matrix(actual, predicted, labels=[False, True]).ravel())
    metrics = counts.metrics(8)
    assert metrics["accuracy"] == accuracy_score(actual, predicted) == 5 / 8
    assert metrics["precision"] == precision_score(actual, predicted) == 2 / 3
    assert metrics["recall"] == recall_score(actual, predicted) == 1 / 2
    assert metrics["f1_score"] == f1_score(actual, predicted) == 4 / 7
    assert metrics["false_alarm_rate"] == 1 - recall_score(actual, predicted, pos_label=False) == 1 / 4


@pytest.mark.parametrize(("counts", "expected"), [
    (Counts(2, 0, 0, 2), (1, 1, 1, 1, 0)),
    (Counts(0, 2, 2, 0), (0, 0, 0, 0, 1)),
    (Counts(2, 0, 0, 0), (1, None, None, None, 0)),
    (Counts(2, 1, 0, 0), (2 / 3, 0, None, 0, 1 / 3)),
    (Counts(0, 0, 0, 2), (1, 1, 1, 1, None)),
    (Counts(0, 0, 2, 0), (0, None, 0, 0, None)),
    (Counts(0, 0, 0, 0), (None, None, None, None, None)),
])
def test_metric_boundaries(counts, expected):
    metrics = counts.metrics(sum(counts.items()))
    assert tuple(metrics[name] for name in ("accuracy", "precision", "recall", "f1_score", "false_alarm_rate")) == expected


def test_quality_rechecks_flags_and_separates_operational_denominator(tmp_path, make_trial):
    trial = make_trial(
        "fixture-quality", [(0, 1), (1, -1), (0, 1), (None, 1), (1, 0), (0, 1), (1, -1)],
        changes={
            0: {"co_frame_id": "3", "co_frame_state": "FRESH"},
            1: {"feature_ready": False, "co_frame_id": "3", "co_frame_state": "REUSED"},
            2: {"valid": False, "safety_status": "SENSOR ERROR"},
            4: {"co_frame_id": "4", "safety_status": "THRESHOLD ALERT"},
            5: {"evaluation_eligible": False},
            6: {"model_status": "MODEL_UNAVAILABLE", "safety_status": "THRESHOLD ALERT"},
        },
    )
    out = evaluate_trials([trial], tmp_path / "evaluation")
    forest, operational = read_csv(out / "metrics_per_trial.csv")
    assert forest["evaluation_type"] == "IF" and operational["evaluation_type"] == "OPERATIONAL"
    assert (forest["total_samples"], forest["eligible_samples"], forest["excluded_samples"]) == ("7", "1", "6")
    assert float(forest["evaluation_coverage"]) == 1 / 7
    assert (forest["tn"], forest["fp"], forest["fn"], forest["tp"]) == ("1", "0", "0", "0")
    assert forest["recall"] == "" and forest["recall_denominator"] == "0"
    assert (operational["eligible_samples"], operational["tn"], operational["tp"]) == ("5", "2", "3")
    if_quality, op_quality = read_csv(out / "data_quality.csv")
    assert json.loads(if_quality["exclusion_reasons"]) == {
        "AMBIGUOUS_OR_UNLABELED": 1, "FLAGGED_INELIGIBLE": 1, "INVALID_IF_PREDICTION": 1,
        "INVALID_SAMPLE": 1, "MODEL_UNAVAILABLE": 1, "WARM_UP": 1,
    }
    assert json.loads(op_quality["exclusion_reasons"]) == {
        "AMBIGUOUS_OR_UNLABELED": 1, "INVALID_SAMPLE": 1, "SENSOR_ERROR": 1,
    }
    assert if_quality["eligibility_flag_mismatches"] == "6"
    assert (if_quality["co_unique_frames"], if_quality["co_frame_reuse"]) == ("2", "1")


@pytest.mark.parametrize(("model_status", "reason"), [
    ("NOT_TRAINED", "MODEL_UNAVAILABLE"), ("MODEL_UNAVAILABLE", "MODEL_UNAVAILABLE"),
])
def test_missing_model_never_produces_if_true_negative(tmp_path, make_trial, model_status, reason):
    trial = make_trial("model-test", [(0, 1)], model_status=model_status, model_hash=None)
    out = evaluate_trials([trial], tmp_path / "evaluation")
    forest, operational = read_csv(out / "metrics_overall.csv")
    assert forest["eligible_samples"] == "0" and forest["tn"] == "0"
    assert forest["accuracy"] == "" and forest["accuracy_denominator"] == "0"
    assert operational["eligible_samples"] == "1"
    assert json.loads(read_csv(out / "data_quality.csv")[0]["exclusion_reasons"]) == {reason: 1}


@pytest.mark.parametrize("column", ["valid", "feature_ready", "evaluation_eligible"])
def test_rejects_nonboolean_strings_even_on_rows_that_would_be_excluded(tmp_path, make_trial, column):
    trial = make_trial("bad-boolean", [(None, None)], changes={0: {column: "0"}})
    out = tmp_path / "evaluation"
    with pytest.raises(ValueError, match=column):
        evaluate_trials([trial], out)
    assert not out.exists()


def test_case_insensitive_boolean_and_explicit_plus_one_prediction(tmp_path, make_trial):
    trial = make_trial(
        "bool-case", [(0, "+1")], changes={0: {
            "valid": "tRuE", "feature_ready": "TRUE", "evaluation_eligible": "true",
        }},
    )
    out = evaluate_trials([trial], tmp_path / "evaluation")
    assert read_csv(out / "metrics_overall.csv")[0]["tn"] == "1"


def test_micro_aggregation_separates_hash_and_config(tmp_path, make_trial):
    trials = [
        make_trial("sensor-a", [(1, -1)], scenario="S2"),
        make_trial("sensor-b", [(1, 1)] * 3, scenario="S3"),
        make_trial("sensor-c", [(0, 1)], scenario="S2"),
        make_trial("sensor-other-hash", [(0, 1)], model_hash=MODEL_B),
        make_trial("sensor-other-config", [(0, 1)], manifest_changes={"moving_average_window": 7}),
        make_trial("unknown-a", [(0, 1)], model_hash=None),
        make_trial("unknown-b", [(0, 1)], model_hash=None),
    ]
    out = evaluate_trials(trials, tmp_path / "evaluation")
    metrics = [row for row in read_csv(out / "metrics_overall.csv") if row["evaluation_type"] == "IF"]
    assert len(metrics) == 5
    merged = next(row for row in metrics if row["trial_count"] == "3")
    assert merged["source"] == "SENSOR" and merged["model_sha256"] == MODEL_A
    assert (merged["tn"], merged["fp"], merged["fn"], merged["tp"], merged["f1_score"]) == ("1", "0", "3", "1", "0.4")
    scenarios = [
        row for row in read_csv(out / "metrics_per_scenario.csv")
        if row["group_id"] == merged["group_id"] and row["evaluation_type"] == "IF"
    ]
    assert [(row["scenario_id"], row["trial_count"]) for row in scenarios] == [("S2", "2"), ("S3", "1")]
    summary = json.loads((out / "evaluation_summary.json").read_text(encoding="utf-8"))
    merged_percentage = next(
        row for row in summary["overall_percentages"]
        if row["group_id"] == merged["group_id"] and row["evaluation_type"] == "IF"
    )
    assert merged_percentage["f1_score"] == 40
    assert summary["confusion_matrix_order"] == [["TN", "FP"], ["FN", "TP"]]
    quality = read_csv(out / "data_quality.csv")
    assert all(row["source"] == "SENSOR" for row in quality)


def test_incomplete_and_failed_trials_reported_but_excluded(tmp_path, make_trial):
    completed = make_trial("good", [(1, -1)])
    truncated = make_trial("truncated", [(0, 1)], manifest_changes={"sample_count": 2})
    missing_labels = make_trial("unlabeled", [(0, 1)])
    (missing_labels / "labeled_samples.csv").unlink()
    trials = [completed, truncated, missing_labels] + [
        make_trial(status.lower(), [(0, 1)], status=status)
        for status in ("RUNNING", "FAILED", "INTERRUPTED")
    ]
    out = evaluate_trials(trials, tmp_path / "evaluation")
    assert {row["trial_id"] for row in read_csv(out / "metrics_per_trial.csv")} == {"good"}
    assert {row["trial_exclusion_reason"] for row in read_csv(out / "data_quality.csv") if row["included"] == "False"} == {
        "LABELED_SAMPLE_COUNT_MISMATCH", "MISSING_LABELED_SAMPLES", "TRIAL_RUNNING", "TRIAL_FAILED", "TRIAL_INTERRUPTED",
    }
    summary = json.loads((out / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert (summary["trial_count"], summary["included_trials"]) == (6, 1)


def test_rejects_duplicate_identity_across_directories(tmp_path, make_trial):
    first = make_trial("same", [(0, 1)], directory="one")
    second = make_trial("SAME", [(0, 1)], directory="two")
    out = tmp_path / "evaluation"
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        evaluate_trials([first, second], out)
    assert not out.exists()


def test_validates_available_event_file_without_changing_labels(tmp_path, make_trial):
    trial = make_trial("sensor-events", [(0, -1)])
    events = trial / "trial_events.csv"
    reference_event = {
        "trial_id": trial.name, "event_id": "fixture-0", "event_start_utc": timestamp(0),
        "event_end_utc": timestamp(1), "affected_gas": "NONE", "label_source": "REFERENCE_NORMAL",
        "notes": "Fixture serving as an independently aligned normal interval",
    }
    write_csv(events, EVENT_FIELDS, [reference_event])
    original = (trial / "labeled_samples.csv").read_bytes()
    out = evaluate_trials([trial], tmp_path / "evaluation")
    assert read_csv(out / "metrics_per_trial.csv")[0]["fp"] == "1"
    write_csv(events, EVENT_FIELDS, [{**reference_event, "event_id": "changed"}])
    with pytest.raises(ValueError, match="disagrees with trial_events"):
        evaluate_trials([trial], tmp_path / "second-evaluation")
    assert (trial / "labeled_samples.csv").read_bytes() == original


def test_rejects_model_prediction_as_label_provenance(tmp_path, make_trial):
    trial = make_trial("bad-source", [(0, -1)], changes={0: {"label_source": "if_prediction"}})
    with pytest.raises(ValueError, match="independent label provenance"):
        evaluate_trials([trial], tmp_path / "evaluation")


def test_evaluates_labeled_output_generated_by_phase_three(tmp_path, make_trial):
    trial = make_trial("phase-three-fixture", [(0, 1), (1, -1)], scenario="S2")
    labeled = trial / "labeled_samples.csv"
    samples = [{key: row[key] for key in EXPERIMENT_FIELDS} for row in read_csv(labeled)]
    labeled.unlink()
    write_csv(trial / "samples.csv", EXPERIMENT_FIELDS, samples)
    write_csv(trial / "trial_events.csv", EVENT_FIELDS, [
        {"trial_id": trial.name, "event_id": "normal", "event_start_utc": timestamp(0),
         "event_end_utc": timestamp(1), "affected_gas": "NONE", "label_source": "REFERENCE_NORMAL",
         "notes": "Independent fixture for baseline"},
        {"trial_id": trial.name, "event_id": "anomaly", "event_start_utc": timestamp(1),
         "event_end_utc": timestamp(2), "affected_gas": "CO2", "label_source": "REFERENCE_EVENT",
         "notes": "Independent fixture for onset"},
    ])
    label_trial(trial)
    out = evaluate_trials([trial], tmp_path / "evaluation")
    forest, operational = read_csv(out / "metrics_overall.csv")
    assert [row["accuracy"] for row in (forest, operational)] == ["1.0", "1.0"]


def test_cli_writes_exact_outputs_and_protects_originals(tmp_path, make_trial, monkeypatch):
    trial = make_trial("fixture-cli", [(0, 1), (1, -1)])
    sample_path = trial / "samples.csv"
    sample_path.write_bytes(b"original sample fixture bytes")
    original = {path.name: path.read_bytes() for path in trial.iterdir()}
    out = tmp_path / "evaluation"
    monkeypatch.setattr("sys.argv", ["offline_evaluation", str(trial), "--output-dir", str(out)])
    main()
    assert {path.name for path in out.iterdir()} == {
        "metrics_per_trial.csv", "metrics_per_scenario.csv", "metrics_overall.csv",
        "confusion_matrix.csv", "data_quality.csv", "evaluation_summary.json", "evaluation.provenance.json",
    }
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(FileExistsError):
        evaluate_trials([trial], out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert {path.name: path.read_bytes() for path in trial.iterdir()} == original


def test_completed_empty_trial_has_blank_denominators_and_undefined_coverage(tmp_path, make_trial):
    trial = make_trial("zero-samples")
    out = evaluate_trials([trial], tmp_path / "evaluation")
    result = read_csv(out / "metrics_overall.csv")[0]
    assert result["eligible_samples"] == result["total_samples"] == "0"
    assert result["evaluation_coverage"] == result["accuracy"] == result["f1_score"] == ""


def test_evaluation_rejects_non_sensor_manifest(tmp_path, make_trial):
    trial = make_trial("legacy-source", source="DUMMY")
    output = tmp_path / "evaluation"
    with pytest.raises(ValueError, match="source SENSOR"):
        evaluate_trials([trial], output)
    assert not output.exists()
