from pathlib import Path

from src.baseline_visualization import baseline_session_figures, generate_baseline_report
from src.provenance import read_json, sha256_file, verify_evaluation


ROOT = Path(__file__).resolve().parents[1]


def test_baseline_report_uses_native_samples_and_resets_ma5_per_session(tmp_path):
    registry = ROOT / "dataset-registry.phase9b.json"
    baseline = ROOT / "data/baselines"
    originals = {path: sha256_file(path) for path in baseline.glob("baseline_sensor_00[123]*")}
    output = generate_baseline_report(registry, tmp_path / "baseline-report")
    audit = read_json(output / "baseline-audit.json")
    assert [session["sample_count"] for session in audit["sessions"]] == [900, 900, 900]
    assert sum(session["feature_ready_count"] for session in audit["sessions"]) == 2672
    assert all(session["co_frame_states"]["REUSED"] > 0 for session in audit["sessions"])
    previous = None
    for session in audit["sessions"]:
        charts, _ = baseline_session_figures(baseline / session["filename"], 3)
        co, co2, sampling = charts
        assert co.data[0].x[0] == co2.data[0].x[0]
        if previous is not None:
            assert co.data[0].x[0] > previous
        previous = co.data[0].x[-1]
        assert all(value is None for value in co.data[1].y[:4])
        assert sampling.data[0].x[0] == co.data[0].x[0]
        assert all(session["session_id"] in chart.layout.title.text for chart in charts)
    assert "MODEL_UNAVAILABLE" not in {session["source"] for session in audit["sessions"]}
    assert [session["model_status"] for session in audit["sessions"]] == ["MODEL_UNAVAILABLE"] * 3
    sealed = verify_evaluation(output, "baseline-report")
    assert len(sealed["upstream"]["baselines"]) == 3
    assert sha256_file(output / "report.html") == sealed["files"]["report.html"]
    assert originals == {path: sha256_file(path) for path in originals}
