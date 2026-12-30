import json
from datetime import datetime, timedelta, timezone

import pytest

from src import acquisition_service
from src.config import DEFAULT_CONFIG
from src.cycle_timing import NS_PER_MS, NS_PER_SECOND, TIMING_FILE, CycleTiming
from src.evaluation_report import build_figures, generate_report, load_report_data
from src.experiment_logging import TRIAL_INTEGRITY, ExperimentLogger, open_experiment
from src.ground_truth import create_trial_events, evaluation_input, label_trial, read_trial_manifest
from src.models import SensorReading
from src.offline_evaluation import evaluate_trials
from src.performance_evaluation import evaluate_performance
from src.provenance import read_json, sha256_file, verify_evaluation
from src.sensor_pipeline import SensorPipeline
from tests.test_performance_evaluation import read_csv


EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)


class ControlledClock:
    def __init__(self):
        self.now = 10 * NS_PER_SECOND
        self.sleeps = []

    def seconds(self):
        return self.now / NS_PER_SECOND

    def ns(self):
        return self.now

    def advance(self, milliseconds):
        self.now += milliseconds * NS_PER_MS

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += round(seconds * NS_PER_SECOND)


class IdleReader:
    def start(self):
        pass

    def stop(self):
        pass

    def open(self):
        pass

    def close(self):
        pass


@pytest.fixture
def clocked_trial(tmp_path, monkeypatch):
    stage_milliseconds = [(100, 100, 100), (200, 300, 500), (1250, 50, 100),
                          (100, 1100, 100), (100, 100, 1500), (50, 50, 50)]
    clock = ControlledClock()
    stages = iter(stage_milliseconds)
    current = None
    process = SensorPipeline.process
    write_sample = ExperimentLogger.write_sample

    def read(*_):
        nonlocal current
        current = next(stages)
        start = clock.seconds()
        clock.advance(current[0])
        stamp = EPOCH + timedelta(seconds=clock.seconds())
        return SensorReading(stamp, clock.seconds(), None, None, valid=False,
                             cycle_start_monotonic=start, cycle_end_monotonic=clock.seconds())

    def process_fixture(pipeline, reading):
        clock.advance(current[1])
        row = process(pipeline, reading)
        # Explicit fixture values isolate a long pipeline/inference stage without fitting.
        row["inference_ms"] = current[1]
        row["processing_total_ms"] = current[1]
        return row

    def flush_fixture(logger, row):
        write_sample(logger, row)
        clock.advance(current[2])

    monkeypatch.setattr(acquisition_service, "_sensor_reading", read)
    monkeypatch.setattr(SensorPipeline, "process", process_fixture)
    monkeypatch.setattr(ExperimentLogger, "write_sample", flush_fixture)
    acquisition_service.run(
        tmp_path / "live.csv", tmp_path / "absent.joblib", tmp_path / "control.json",
        max_samples=len(stage_milliseconds), lock_path=tmp_path / "lock", platform_name="posix",
        sensor_readers_factory=lambda: (IdleReader(), IdleReader()),
        trial_id="controlled", scenario_id="S2", experiments_dir=tmp_path,
        clock=clock.seconds, clock_ns=clock.ns, sleep_fn=clock.sleep,
    )
    trial = tmp_path / "controlled"
    label_trial(trial)
    return trial, clock


def test_controlled_deadline_boundaries_and_unmodified_catchup(tmp_path, clocked_trial):
    trial, clock = clocked_trial
    assert clock.sleeps == pytest.approx([0.7, 0, 0, 0, 0])
    out = evaluate_performance([trial], tmp_path / "performance")
    rows = read_csv(out / "deadline_cycles.csv")
    assert [int(row["scheduled_release_monotonic_ns"]) for row in rows] == [
        (10 + index) * NS_PER_SECOND for index in range(6)
    ]
    assert [row["deadline_missed"] for row in rows] == ["False", "False", "True", "True", "True", "True"]
    assert rows[1]["actual_cycle_finish_monotonic_ns"] == rows[1]["scheduled_deadline_monotonic_ns"]
    assert [float(row["schedule_start_delay_ms"]) for row in rows] == [0, 0, 0, 400, 700, 1400]
    assert [float(row["acquisition_time_ms"]) for row in rows] == [100, 200, 1250, 100, 100, 50]
    assert [float(row["cycle_execution_ms"]) for row in rows] == [300, 1000, 1400, 1300, 1700, 150]
    assert [float(row["deadline_lateness_ms"]) for row in rows] == [0, 0, 400, 700, 1400, 550]
    assert all(row["skipped_sampling_slots"] == "0" for row in rows)
    assert rows[-1]["backlog_slots_at_start"] == "1"
    assert int(rows[4]["actual_cycle_finish_monotonic_ns"]) - int(rows[4]["pipeline_finish_monotonic_ns"]) == 1500 * NS_PER_MS

    summary = read_csv(out / "sampling_performance.csv")
    assert {item["scope"] for item in summary} == {"trial", "scenario", "overall"}
    for row in summary:
        assert int(row["total_recorded_cycles"]) == int(row["timing_eligible_cycles"]) == 6
        assert row["timing_coverage"] == "1.0"
        assert (row["deadline_met_count"], row["deadline_missed_count"], row["observed_overruns"]) == ("2", "4", "3")
        assert float(row["deadline_miss_rate"]) == pytest.approx(4 / 6)
        assert float(row["deadline_lateness_ms_mean"]) == pytest.approx(3050 / 6)
        assert float(row["missed_deadline_lateness_ms_mean"]) == 762.5
        assert row["cycle_execution_ms_maximum"] == "1700.0"
    manifest = read_trial_manifest(trial)
    assert verify_evaluation(out, "performance")["trials"][trial.name]["timing_ledger_sha256"] == sha256_file(
        trial / TIMING_FILE
    )
    assert manifest["timing_ledger_sha256"] == read_json(trial / TRIAL_INTEGRITY)["timing_ledger_sha256"]


def test_provenance_rejects_edited_timing_ledger(tmp_path, clocked_trial):
    trial, _ = clocked_trial
    ledger = trial / TIMING_FILE
    ledger.write_bytes(ledger.read_bytes() + b"\n")
    for evaluator in (evaluate_performance, evaluate_trials):
        with pytest.raises(ValueError, match="SHA-256 mismatch for cycle_timing.csv"):
            evaluator([trial], tmp_path / "invalid")


def test_report_deadline_figures_and_seven_tables(tmp_path, clocked_trial):
    trial, _ = clocked_trial
    classification = evaluate_trials([trial], tmp_path / "classification")
    performance = evaluate_performance([trial], tmp_path / "performance")
    charts = build_figures(load_report_data([trial], classification, performance))
    deadline = next(fig for fig in charts if "Deadline sampling" in fig.layout.title.text)
    assert any(trace.name == "Deadline terlewat" and len(trace.x) == 4 for trace in deadline.data)
    assert any(trace.name == "Slot dilewati" and set(trace.y) == {0} for trace in deadline.data)
    report = generate_report([trial], classification, performance, tmp_path / "report")
    assert len(list((report / "tables").glob("*.csv"))) == 7
    row, = read_csv(report / "tables" / "table_sampling_performance.csv", scope="trial")
    assert row["deadline_missed_count"] == "4"
    assert verify_evaluation(report, "report")["trials"][trial.name]["timing_ledger_sha256"] == sha256_file(
        trial / TIMING_FILE
    )


def _partial_trial(root, timing, *, name="partial"):
    pipeline = SensorPipeline(None, instrument=True)
    with open_experiment(trial_id=name, scenario_id="S1", source="SENSOR", config=DEFAULT_CONFIG,
                         model_status="MODEL_UNAVAILABLE", model_path=root / "missing.joblib", root=root) as logger:
        logger.write_sample(pipeline.process(SensorReading(EPOCH, 0, None, None, valid=False)))
        logger.write_cycle_timing(timing)
    trial = root / name
    create_trial_events(trial)
    label_trial(trial)
    return trial


def test_missing_endpoint_remains_unavailable_and_excluded(tmp_path):
    trial = _partial_trial(tmp_path, CycleTiming(0, 0, NS_PER_SECOND, 0, 10, 20, None))
    out = evaluate_performance([trial], tmp_path / "performance")
    row, = read_csv(out / "deadline_cycles.csv")
    assert (row["timing_eligible"], row["cycle_execution_ms"], row["deadline_missed"]) == ("False", "", "")
    summary, = read_csv(out / "sampling_performance.csv", scope="trial")
    assert (summary["deadline_observations"], summary["deadline_miss_rate"], summary["deadline_missed_count"]) == ("0", "", "")
    assert summary["cycle_timing_status"] == "NO_ELIGIBLE_CYCLES"


def test_missing_ledger_row_does_not_count_a_recorded_cycle_as_skipped(tmp_path):
    pipeline = SensorPipeline(None, instrument=True)
    with open_experiment(trial_id="gap", scenario_id="S1", source="SENSOR", config=DEFAULT_CONFIG,
                         model_status="MODEL_UNAVAILABLE", model_path=tmp_path / "absent.joblib",
                         root=tmp_path) as logger:
        for index in range(3):
            logger.write_sample(pipeline.process(
                SensorReading(EPOCH + timedelta(seconds=index), index, None, None, valid=False)
            ))
            if index != 1:
                release = index * NS_PER_SECOND
                logger.write_cycle_timing(CycleTiming(index, release, release + NS_PER_SECOND, release,
                                                       release + 100, release + 200, release + 300))
    trial = tmp_path / "gap"
    create_trial_events(trial)
    label_trial(trial)
    out = evaluate_performance([trial], tmp_path / "performance")
    summary, = read_csv(out / "sampling_performance.csv", scope="trial")
    assert (summary["cycle_timing_status"], summary["timing_eligible_cycles"],
            summary["skipped_sampling_slots"], summary["slot_audit_observations"]) == ("PARTIAL", "2", "0", "1")
    assert float(summary["timing_coverage"]) == pytest.approx(2 / 3)
    first, second = read_csv(out / "deadline_cycles.csv")
    assert (first["skipped_sampling_slots"], second["skipped_sampling_slots"]) == ("0", "")


def test_invalid_monotonic_order_rejected_even_with_matching_hash(tmp_path):
    trial = _partial_trial(tmp_path, CycleTiming(0, 0, NS_PER_SECOND, 50, 30, 100, 200))
    with pytest.raises(ValueError, match="Invalid monotonic cycle timing order"):
        evaluate_performance([trial], tmp_path / "performance")


def test_explicit_slot_jump_is_distinct_from_delayed_start():
    first = CycleTiming(0, 0, NS_PER_SECOND, 0, 100, 200, 300)
    later = CycleTiming(3, 3 * NS_PER_SECOND, 4 * NS_PER_SECOND,
                        3 * NS_PER_SECOND, 3 * NS_PER_SECOND + 100, 3 * NS_PER_SECOND + 200, 3 * NS_PER_SECOND + 300)
    measurements = later.metrics(NS_PER_SECOND, first)
    assert measurements["skipped_sampling_slots"] == 2
    assert measurements["backlog_slots_at_start"] == 0
    assert measurements["deadline_missed"] is False


def test_legacy_sealed_schema_still_verifies(tmp_path):
    name = "legacy-sealed"
    trial = _partial_trial(tmp_path, CycleTiming(0, 0, NS_PER_SECOND, 0, 100, 200, 300), name=name)
    # Construct an isolated 1.1 fixture with its historical manifest and seal formats.
    (trial / "labeled_samples.csv").unlink()
    (trial / "labeled_samples.csv.provenance.json").unlink()
    (trial / TIMING_FILE).unlink()
    manifest = read_trial_manifest(trial)
    manifest.update(experiment_schema_version="1.1")
    for field in ("cycle_timing", "timing_ledger_sha256", "timing_record_count"):
        manifest.pop(field)
    manifest_file = trial / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    seal = read_json(trial / TRIAL_INTEGRITY)
    seal.update(schema_version="1.0", manifest_sha256=sha256_file(manifest_file))
    seal.pop("timing_ledger_sha256")
    (trial / TRIAL_INTEGRITY).write_text(json.dumps(seal), encoding="utf-8")
    label_trial(trial)
    assert evaluation_input(trial, read_trial_manifest(trial))["provenance_status"] == "VERIFIED"
    out = evaluate_performance([trial], tmp_path / "performance")
    summary, = read_csv(out / "sampling_performance.csv", scope="trial")
    assert (summary["cycle_timing_status"], summary["timing_coverage"], summary["deadline_miss_rate"]) == (
        "LEGACY_UNAVAILABLE", "", "",
    )
