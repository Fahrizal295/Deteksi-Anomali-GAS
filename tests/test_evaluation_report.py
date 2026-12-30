import csv
import importlib.util
import json

import plotly.graph_objects as go
import pytest

from src.evaluation_report import build_figures, generate_report, load_report_data, main
from src.ground_truth import parse_utc
from src.offline_evaluation import evaluate_trials
from src.performance_evaluation import evaluate_performance
from src.provenance import OUTPUT_PROVENANCE, verify_evaluation
from tests.test_performance_evaluation import event, make_trial, read_csv, stamp, write_csv


@pytest.fixture
def report_inputs(tmp_path, make_trial):
    sensor = make_trial("windows-sensor", [
        {}, {"valid": False, "safety_status": "SENSOR ERROR", "co_ppm": 99, "co_ma": 50, "anomaly_score": -4},
        {"if_prediction": -1, "safety_status": "EARLY WARNING", "anomaly_score": -0.35},
        {"co2_ppm": 1050, "co2_ma": 600, "safety_status": "THRESHOLD ALERT"},
        {"if_prediction": -1, "decision_timestamp": stamp(6)}, {},
    ], events=[event("baseline", 0, 2, label="REFERENCE_NORMAL"), event("first", 2, 4, crossing=3),
               event("missed", 4, 6)])
    pi = make_trial("pi-sensor", [{}], scenario="S1", os_name="Linux", hardware="Raspberry Pi 4 Model B",
                    events=[event("normal", 0, 1, label="REFERENCE_NORMAL")])
    trials = [sensor, pi]
    return trials, evaluate_trials(trials, tmp_path / "classification"), evaluate_performance(trials, tmp_path / "performance")


def test_report_cli_outputs_tables_html_and_protects_existing_inputs(tmp_path, report_inputs, monkeypatch, capsys):
    trials, classification, performance = report_inputs
    originals = {path: path.read_bytes() for root in (*trials, classification, performance)
                 for path in root.iterdir() if path.is_file()}
    output = tmp_path / "report"
    monkeypatch.setattr("sys.argv", [
        "evaluation_report", *(str(path) for path in trials), "--classification-dir", str(classification),
        "--performance-dir", str(performance), "--output-dir", str(output),
    ])
    main()
    assert "report.html" in capsys.readouterr().out
    html = (output / "report.html").read_text(encoding="utf-8")
    assert "<script src='plotly.min.js'>" in html and "Plotly.newPlot" in html
    assert "SENSOR" in html and "Raspberry Pi 4 Model B" in html
    assert (output / "plotly.min.js").stat().st_size > 10000
    names = ("confusion_matrix", "classification_metrics", "detection_latency", "early_warning",
             "computation_time", "sampling_performance", "data_quality")
    assert {f"table_{name}.{suffix}" for name in names for suffix in ("md", "csv")} == {
        path.name for path in (output / "tables").iterdir()
    }
    with pytest.raises(FileExistsError):
        generate_report(trials, classification, performance, output)
    assert (output / "report.html").read_text(encoding="utf-8") == html
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_research_tables_preserve_evaluator_values_and_render_undefined(tmp_path, report_inputs):
    trials, classification, performance = report_inputs
    out = generate_report(trials, classification, performance, tmp_path / "report")
    cases = (
        (classification, "metrics_per_trial", "classification_metrics"),
        (classification, "confusion_matrix", "confusion_matrix"),
        (classification, "data_quality", "data_quality"),
        (performance, "detection_latency_per_event", "detection_latency"),
        (performance, "early_warning_summary", "early_warning"),
        (performance, "computation_time_overall", "computation_time"),
        (performance, "sampling_performance", "sampling_performance"),
    )
    for folder, filename, table in cases:
        original = read_csv(folder / f"{filename}.csv")
        rendered = read_csv(out / "tables" / f"table_{table}.csv", tabel_sumber=filename)
        assert [{key: new[key] for key in old} for new, old in zip(rendered, original)] == original
        assert all(row["source"] == "SENSOR" for row in rendered)
    assert "N/A" in (out / "tables" / "table_classification_metrics.md").read_text(encoding="utf-8")
    assert "0.80" in (out / "tables" / "table_early_warning.md").read_text(encoding="utf-8")
    missed = read_csv(out / "tables" / "table_detection_latency.csv",
                      tabel_sumber="detection_latency_per_event", event_id="missed")
    assert missed and all(row["detection_latency_s"] == "" and row["status"] == "INSUFFICIENT_DATA" for row in missed)


def test_figures_keep_invalid_gaps_mark_events_and_separate_platforms(report_inputs):
    data = load_report_data(*report_inputs)
    sensor = build_figures(data)
    timeline = next(fig for fig in sensor if "Linimasa windows-sensor" in fig.layout.title.text)
    traces = {trace.name: trace for trace in timeline.data}
    for trace in ("Skor anomali", "Prediksi IF"):
        assert traces[trace].y[1] is None
    co = next(fig for fig in sensor if "Konsentrasi CO · windows-sensor" in fig.layout.title.text)
    co2 = next(fig for fig in sensor if "Konsentrasi CO₂ · windows-sensor" in fig.layout.title.text)
    assert co.data[0].y[1] is None and co.data[1].y[1] is None
    assert co.data[0].connectgaps is False and co2.data[0].name == "CO₂ mentah"
    assert traces["Status operasional"].y[1] == 3
    assert list(traces["Deteksi IF"].x) == [parse_utc(stamp(2.2), "fixture")]
    assert list(traces["Crossing referensi"].x) == [parse_utc(stamp(3), "fixture")]
    assert list(traces["Prediksi anomali valid"].y) == [-0.35]
    assert any(shape.y0 == shape.y1 == 0 for shape in timeline.layout.shapes)
    assert any(shape.x0 == parse_utc(stamp(2), "fixture") and shape.x1 == parse_utc(stamp(4), "fixture")
               for shape in timeline.layout.shapes)
    assert "Ambang 35 ppm" in [annotation.text for annotation in co.layout.annotations]
    temporal = next(fig for fig in sensor if "Performa temporal · Windows" in fig.layout.title.text)
    assert any(trace.name == "Cakupan keputusan tidak cukup (IF)" for trace in temporal.data)
    assert all(None not in trace.y for trace in temporal.data)
    matrices = [fig for fig in sensor if "Matriks konfusi" in fig.layout.title.text]
    assert len(matrices) == 2 and all(len(trace.z) == 2 for matrix in matrices for trace in matrix.data)
    windows = next(fig for fig in sensor if "Waktu komputasi · Windows" in fig.layout.title.text)
    raspberry = next(fig for fig in sensor if "Waktu komputasi · Linux" in fig.layout.title.text)
    assert "Raspberry Pi 4 Model B" in raspberry.layout.title.text
    assert all(trace.name != "pi-sensor" for trace in windows.data)
    assert any("Sampling windows-sensor" in fig.layout.title.text for fig in sensor)


def test_completed_empty_trial_renders_without_inventing_observations(tmp_path, make_trial):
    trials = [make_trial("empty-trial", [], scenario="S1")]
    classification = evaluate_trials(trials, tmp_path / "classification")
    performance = evaluate_performance(trials, tmp_path / "performance")
    loaded = load_report_data(trials, classification, performance)
    figs = build_figures(loaded)
    assert not figs[0].data
    assert any("N/A" in label.text for label in figs[0].layout.annotations)
    out = generate_report(trials, classification, performance, tmp_path / "report")
    assert "N/A" in (out / "report.html").read_text(encoding="utf-8")


def test_rejects_stale_manifest_mismatched_scope_and_trial_selection(tmp_path, report_inputs):
    trials, classification, performance = report_inputs
    with pytest.raises(ValueError, match="Trial input SHA-256 or identity"):
        generate_report(trials[:-1], classification, performance, tmp_path / "subset")
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        generate_report([*trials, trials[0]], classification, performance, tmp_path / "duplicate")
    path = performance / "computation_time_overall.csv"
    original = path.read_bytes()
    rows = read_csv(path)
    rows[0]["hardware_platform"] = "different"
    write_csv(path, tuple(rows[0]), rows)
    with pytest.raises(ValueError, match="Evaluation output SHA-256 mismatch"):
        generate_report(trials, classification, performance, tmp_path / "wrong-table")
    path.write_bytes(original)
    manifest_path = trials[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({**manifest, "moving_average_window": 7}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch for manifest"):
        generate_report(trials, classification, performance, tmp_path / "stale-config")
    assert not (tmp_path / "stale-config").exists()


def test_rejects_different_reference_crossing_after_phase_five(tmp_path, report_inputs):
    trials, classification, performance = report_inputs
    events = trials[0] / "trial_events.csv"
    rows = read_csv(events)
    rows[1]["reference_crossing_utc"] = stamp(3.5)
    write_csv(events, tuple(rows[0]), rows)
    with pytest.raises(ValueError, match="SHA-256 mismatch for trial_events"):
        generate_report(trials, classification, performance, tmp_path / "stale-event")


def test_report_rejects_legacy_performance_version(tmp_path, report_inputs):
    trials, classification, performance = report_inputs
    seal = performance / OUTPUT_PROVENANCE
    record = json.loads(seal.read_text(encoding="utf-8"))
    record["evaluator_version"] = "1.2"
    seal.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible evaluation provenance"):
        generate_report(trials, classification, performance, tmp_path / "incompatible-report")


def test_visualization_gap_audit_and_model_unavailable_status(tmp_path, make_trial):
    timing = (0, 1, 4, 10, 11, 17)
    rows = [
        {"timestamp": stamp(t), "decision_timestamp": stamp(t + 0.2), "co_frame_state": "REUSED",
         "co_ppm": index + 1, "co2_ppm": 400 + index, "anomaly_score": 0.75}
        for index, t in enumerate(timing)
    ]
    rows[4].update(valid=False, co_ppm=9999, co2_ppm=None, safety_status="SENSOR ERROR")
    trials = [make_trial("gaps", rows, model_status="MODEL_UNAVAILABLE", events=[
        event("trigger", 0, 18), event("ambiguous", 18, 20, label="REFERENCE_AMBIGUOUS"),
    ]), make_trial("separate", [{"timestamp": stamp(32), "decision_timestamp": stamp(32.2)}])]
    cls = evaluate_trials(trials, tmp_path / "classification")
    perf = evaluate_performance(trials, tmp_path / "performance")
    figures = build_figures(load_report_data(trials, cls, perf))
    gas = next(fig for fig in figures if "Konsentrasi CO · gaps" in fig.layout.title.text)
    x = [t.isoformat() for t in gas.data[0].x]
    assert x == [stamp(t) for t in (0, 1, 4, 10, 10, 11, 17, 17)]
    assert list(gas.data[0].y) == [1, 2, 3, None, 4, None, None, 6]
    assert gas.layout.yaxis.title.text == "CO (ppm)"
    other = next(fig for fig in figures if "Konsentrasi CO · separate" in fig.layout.title.text)
    assert [t.isoformat() for t in other.data[0].x] == [stamp(32)]
    timeline = next(fig for fig in figures if "Linimasa gaps" in fig.layout.title.text)
    traces = {trace.name: trace for trace in timeline.data}
    assert all(value is None for value in traces["Skor anomali"].y)
    assert all(value is None for value in traces["Prediksi IF"].y)
    assert "Model · MODEL_UNAVAILABLE" in traces
    assert any("Model tidak tersedia (IF)" == trace.name for fig in figures for trace in fig.data)
    assert any("Ground truth ambigu" == trace.name for fig in figures for trace in fig.data)
    out = generate_report(trials, cls, perf, tmp_path / "report", gap_seconds=4.5)
    provenance = verify_evaluation(out, "report")
    assert provenance["evaluator_version"] == "1.5"
    assert provenance["configuration"]["visualization"]["gap_threshold_seconds"] == 4.5
    assert provenance["configuration"]["acquisition_gaps"]["gaps"]["count"] == 2
    assert provenance["configuration"]["acquisition_gaps"]["gaps"]["total_seconds"] == 12
    assert not provenance["configuration"]["acquisition_gaps"]["separate"]["count"]


@pytest.mark.parametrize("gap", [0, -3, float("inf"), float("nan")])
def test_invalid_gap_threshold_rejected_before_output(tmp_path, gap):
    with pytest.raises(ValueError, match="finite and positive"):
        generate_report([], tmp_path, tmp_path, tmp_path / "invalid", gap_seconds=gap)
    assert not (tmp_path / "invalid").exists()


def test_report_rejects_non_sensor_trial_even_with_saved_evaluations(tmp_path, report_inputs):
    trials, classification, performance = report_inputs
    path = trials[0] / "manifest.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**original, "source": "DUMMY"}), encoding="utf-8")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="source SENSOR"):
        generate_report(trials, classification, performance, output)
    assert not output.exists()


def test_static_options_request_png_and_svg_and_keep_html(tmp_path, make_trial, monkeypatch):
    trials = [make_trial("static-fixture", [], scenario="S1")]
    classification = evaluate_trials(trials, tmp_path / "classification")
    performance = evaluate_performance(trials, tmp_path / "performance")
    generated = []

    def export(figure, *, format, width, height, scale):
        generated.append((format, width, height, scale))
        if "Matriks konfusi" in figure.layout.title.text:
            assert not figure.layout.updatemenus
            assert len(figure.data) == 1 and figure.data[0].visible
        return b"test fixture"

    monkeypatch.setattr(go.Figure, "to_image", export)
    output = generate_report(trials, classification, performance, tmp_path / "report", static_formats=("png", "svg"))
    assert generated and all(width == 1500 and height > 0 for _, width, height, _ in generated)
    assert {scale for fmt, _, _, scale in generated if fmt == "png"} == {2}
    assert {path.suffix for path in (output / "figures").iterdir()} == {".png", ".svg"}
    assert len(list((output / "figures").glob("*-matriks-*.svg"))) == 6
    assert "figures/grafik-001.png" in (output / "report.html").read_text(encoding="utf-8")


def test_missing_static_backend_reports_the_limitation_and_keeps_html(tmp_path, make_trial, monkeypatch, capsys):
    trials = [make_trial("without-kaleido", [], scenario="S1")]
    classification = evaluate_trials(trials, tmp_path / "classification")
    performance = evaluate_performance(trials, tmp_path / "performance")

    def no_browser(*args, **kwargs):
        raise RuntimeError("Chrome tidak tersedia")

    monkeypatch.setattr(go.Figure, "to_image", no_browser)
    output = generate_report(trials, classification, performance, tmp_path / "report", static_formats=("png", "svg"))
    assert "Chrome tidak tersedia" in capsys.readouterr().out
    assert "Chrome tidak tersedia" in (output / "report.html").read_text(encoding="utf-8")
    assert not list((output / "figures").iterdir())


@pytest.mark.skipif(importlib.util.find_spec("kaleido") is None, reason="Kaleido optional is not installed")
def test_kaleido_renders_real_png_and_svg():
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
    try:
        png = figure.to_image(format="png", width=1400, height=500, scale=2)
        svg = figure.to_image(format="svg", width=1400, height=500)
    except RuntimeError as exc:
        if "Chrome" not in str(exc) and "browser" not in str(exc):
            raise
        pytest.skip(str(exc))
    assert png.startswith(b"\x89PNG")
    assert int.from_bytes(png[16:20], "big") == 2800
    assert b"<svg" in svg
