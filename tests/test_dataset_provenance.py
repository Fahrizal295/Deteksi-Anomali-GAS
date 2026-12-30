import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import DEFAULT_CONFIG
from src.dataset_registry import OFFICIAL_REGISTRY, verify_registry
from src.evaluation_report import generate_report
from src.experiment_logging import TRIAL_INTEGRITY, open_experiment
from src.ground_truth import (
    EVENT_FIELDS, evaluation_input, label_paths, label_trial, read_trial_manifest, verify_label_provenance,
)
from src.models import SensorReading
from src.offline_evaluation import compatibility_group, evaluate_trials
from src.offline_training import review_training_plan
from src.performance_evaluation import evaluate_performance
from src.provenance import OUTPUT_PROVENANCE, read_json, sha256_file, verify_evaluation
from src.sensor_pipeline import SensorPipeline

ROOT = Path(__file__).resolve().parents[1]


def put_json(path, record):
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def write_ledger(folder, revision=1, *, unknown=False):
    events, _, _ = label_paths(folder, revision)
    with events.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, EVENT_FIELDS)
        writer.writeheader()
        if not unknown:
            writer.writerow({
                "trial_id": folder.name, "event_id": "normal-reference", "affected_gas": "NONE",
                "label_source": "REFERENCE_NORMAL", "event_start_utc": "2020-01-01T00:00:00Z",
                "event_end_utc": "2099-01-01T00:00:00Z",
                "notes": "Unit fixture for a clock-aligned normal reference record",
            })


@pytest.fixture
def make_trial(tmp_path):
    def create(name="sealed", *, interrupted=False):
        pipeline = SensorPipeline(None, model_status="MODEL_UNAVAILABLE", instrument=True)
        try:
            with open_experiment(
                trial_id=name, scenario_id="S1", source="SENSOR", config=DEFAULT_CONFIG,
                model_status="MODEL_UNAVAILABLE", model_path=tmp_path / "absent.joblib", root=tmp_path,
                dataset_role="PILOT",
            ) as logger:
                assert not (tmp_path / name / TRIAL_INTEGRITY).exists()
                logger.write_sample(pipeline.process(SensorReading(
                    datetime.now(timezone.utc), 1.0, 1.0, 500.0, valid=True,
                )))
                if interrupted:
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            if not interrupted:
                raise
        return tmp_path / name
    return create


@pytest.mark.parametrize(("file", "error"), [
    ("samples.csv", "SHA-256 mismatch for samples.csv"),
    ("manifest.json", "SHA-256 mismatch for manifest.json"),
    ("trial_events.csv", "SHA-256 mismatch for trial_events.csv"),
    ("labeled_samples.csv", "SHA-256 mismatch for labeled_samples.csv"),
])
def test_mutated_final_artifacts_rejected_by_both_evaluators(tmp_path, make_trial, file, error):
    trial = make_trial()
    write_ledger(trial)
    label_trial(trial)
    path = trial / file
    path.write_bytes(path.read_bytes() + b"\n")
    for evaluate in (evaluate_trials, evaluate_performance):
        with pytest.raises(ValueError, match=error):
            evaluate([trial], tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


@pytest.mark.parametrize(("file", "error"), [
    ("manifest.json", "manifest.json"),
    (TRIAL_INTEGRITY, "Missing trial checksum"),
    ("labeled_samples.csv.provenance.json", "Missing ground truth checksum"),
    ("trial_events.csv", "Missing file.*trial_events.csv"),
])
def test_missing_final_artifact_does_not_trigger_resealing(tmp_path, make_trial, file, error):
    trial = make_trial()
    write_ledger(trial)
    label_trial(trial)
    (trial / file).unlink()
    with pytest.raises(ValueError, match=error):
        evaluate_trials([trial], tmp_path / "classification")
    assert not (trial / file).exists()


def test_interrupted_trial_keeps_raw_data_but_never_produces_final_metrics(tmp_path, make_trial):
    trial = make_trial(interrupted=True)
    manifest = read_trial_manifest(trial)
    assert manifest["trial_status"] == "INTERRUPTED" and manifest["sample_count"] == 1
    assert manifest["dataset_sha256"] == sha256_file(trial / "samples.csv")
    with pytest.raises(ValueError, match="Finish the trial"):
        label_trial(trial)
    evaluate_trials([trial], tmp_path / "classification")
    output = verify_evaluation(tmp_path / "classification", "classification")
    assert output["trials"][trial.name]["provenance_status"] == "INCOMPLETE"
    assert not read_json(tmp_path / "classification" / "evaluation_summary.json")["included_trials"]


def test_trial_policy_is_validated_and_partitions_compatibility(make_trial):
    trial = make_trial()
    manifest = read_trial_manifest(trial)
    group, _ = compatibility_group(manifest)
    assert group != compatibility_group({**manifest, "co_max_frame_age_seconds": 1.25})[0]
    with pytest.raises(ValueError, match="Incompatible preprocessing policy"):
        compatibility_group({**manifest, "preprocessing_policy_id": "legacy-fresh-only"})


def test_ledger_revisions_bind_evaluators_and_reports(tmp_path, make_trial):
    trial = make_trial()
    write_ledger(trial)
    initial = label_trial(trial)
    original = {path.name: sha256_file(path) for path in trial.iterdir()}
    write_ledger(trial, 2, unknown=True)
    with pytest.raises(ValueError, match="requires a reason"):
        label_trial(trial, 2)
    revised = label_trial(trial, 2, "Reference uncertainty confirmed on review")
    with pytest.raises(FileExistsError):
        label_trial(trial, 2, "Second attempt")
    assert revised != initial
    assert all(sha256_file(trial / name) == digest for name, digest in original.items())
    manifest = read_trial_manifest(trial)
    revision = verify_label_provenance(trial, manifest, 2)
    assert revision["previous_revision_sha256"] == original[label_paths(trial)[2].name]
    for evaluate, folder in ((evaluate_trials, "classification"), (evaluate_performance, "performance")):
        evaluate([trial], tmp_path / folder, label_revision=2)
        sealed = verify_evaluation(tmp_path / folder, folder)
        assert sealed["trials"][trial.name] == evaluation_input(trial, manifest, 2)
    classification = tmp_path / "classification"
    performance = tmp_path / "performance"
    report = generate_report([trial], classification, performance, tmp_path / "report")
    with (classification / "metrics_per_trial.csv").open(newline="", encoding="utf-8") as stream:
        assert all(row["classification_valid"] == "False" and row["eligible_samples"] == "0"
                   for row in csv.DictReader(stream))
    assert verify_evaluation(report, "report")["upstream"]["classification"] == sha256_file(
        classification / OUTPUT_PROVENANCE
    )
    legacy_revision = evaluate_trials([trial], tmp_path / "different-revision")
    with pytest.raises(ValueError, match="disagree on inputs or label revision"):
        generate_report([trial], legacy_revision, performance, tmp_path / "mixed-report")
    report_file = next(path for path in report.glob("*.html"))
    report_file.write_bytes(report_file.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="Evaluation output SHA-256"):
        verify_evaluation(report, "report")


def test_original_baseline_registry_and_training_plan_are_read_only():
    originals = sorted((ROOT / "data/baselines").glob("baseline_sensor_00[1-3]*"))
    before = {path: sha256_file(path) for path in originals}
    assert len(before) == 9
    result = verify_registry(ROOT / OFFICIAL_REGISTRY)
    verified = [entry for entry in result["datasets"] if entry["status"] == "VERIFIED"]
    assert [(item["sample_count"], item["column_count"]) for item in verified] == [(900, 29)] * 3
    assert all(item["role"] == "TRAINING" for item in verified)
    review = review_training_plan(ROOT / "training-plan.phase9b.json")
    assert review["training_sample_count"] == 2672
    assert review["validation_session_ids"] == ["baseline_sensor_005"]
    assert not review["ready_to_fit"]
    assert {path: sha256_file(path) for path in originals} == before


@pytest.mark.parametrize("held_out", ["baseline_sensor_005", "final-trial"])
def test_official_training_plan_rejects_registry_holdouts_without_attempting_read(tmp_path, held_out):
    (tmp_path / "data").mkdir()
    shutil.copytree(ROOT / "data/baselines", tmp_path / "data/baselines")
    registry = read_json(ROOT / OFFICIAL_REGISTRY)
    registry["datasets"].append({"session_id": "final-trial", "role": "TESTING", "status": "PENDING"})
    put_json(tmp_path / OFFICIAL_REGISTRY, registry)
    plan = read_json(ROOT / "training-plan.phase9b.json")
    plan["testing_session_ids"] = ["final-trial"]
    plan["training_datasets"] = [f"data/baselines/{held_out}.csv"]
    plan_path = tmp_path / "plan.json"
    put_json(plan_path, plan)
    with pytest.raises(ValueError, match="Dataset registry excludes .* from training"):
        review_training_plan(plan_path)


@pytest.mark.parametrize(("change", "message"), [
    ({"sha256": "duplicate"}, "duplicate dataset SHA-256"),
    ({"session_id": "baseline_sensor_001"}, "Duplicate dataset session identity"),
    ({"source": "DUMMY"}, "requires SENSOR"),
    ({"session_id": "baseline_sensor_005"}, "invalid official role"),
])
def test_registry_rejects_cross_split_duplicates_and_non_sensor(tmp_path, change, message):
    (tmp_path / "data").mkdir()
    shutil.copytree(ROOT / "data/baselines", tmp_path / "data/baselines")
    registry = read_json(ROOT / OFFICIAL_REGISTRY)
    first = registry["datasets"][0]
    if change.get("session_id") == "baseline_sensor_005":
        registry["datasets"] = [entry for entry in registry["datasets"] if entry.get("session_id") != "baseline_sensor_005"]
    entry = {**first, "role": "TESTING", "session_id": "final1", **change}
    if change.get("sha256") != "duplicate":
        entry["sha256"] = "9" * 64
    else:
        entry["sha256"] = first["sha256"]
    registry["datasets"].append(entry)
    path = tmp_path / OFFICIAL_REGISTRY
    put_json(path, registry)
    with pytest.raises(ValueError, match=message):
        verify_registry(path)


def test_registry_rejects_overlapping_acquisition_periods(tmp_path):
    (tmp_path / "data").mkdir()
    shutil.copytree(ROOT / "data/baselines", tmp_path / "data/baselines")
    registry = read_json(ROOT / OFFICIAL_REGISTRY)
    first, second = registry["datasets"][:2]
    baseline = tmp_path / second["filename"]
    manifest = baseline.with_suffix(".csv.manifest.json")
    record = read_json(manifest)
    first_manifest = (tmp_path / first["filename"]).with_suffix(".csv.manifest.json")
    record["start_timestamp_utc"] = read_json(first_manifest)["end_timestamp_utc"]
    put_json(manifest, record)
    second["manifest_sha256"] = sha256_file(manifest)
    baseline.with_suffix(".sha256").write_text(
        f"{second['sha256']}  {baseline.name}\n{second['manifest_sha256']}  {manifest.name}\n", encoding="utf-8",
    )
    path = tmp_path / OFFICIAL_REGISTRY
    put_json(path, registry)
    with pytest.raises(ValueError, match="Dataset timestamp overlap"):
        verify_registry(path)
