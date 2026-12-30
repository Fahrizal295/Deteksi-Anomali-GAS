"""Export offline plots from verified SENSOR baselines without model fitting."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from html import escape
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from .acquisition_service import BASELINE_FIELDS
from .config import DEFAULT_CONFIG
from .dataset_registry import OFFICIAL_REGISTRY, verify_registry
from .evaluation_report import (
    COLORS, DEFAULT_GAP_SECONDS, PlotTimeline, _figure_gallery, _gas_figure, _layout,
    _sampling_figure, _visualization_config,
)
from .ground_truth import parse_utc, read_csv_rows
from .offline_training import _baseline_features, _baseline_observations
from .preprocessing import CO_FRAME_POLICY_ID
from .provenance import manifest_path, read_json, seal_evaluation, sha256_file, write_new_json


def baseline_session_figures(dataset: Path, gap_seconds: float) -> tuple[list[go.Figure], dict]:
    observations, identity = _baseline_observations(dataset, DEFAULT_CONFIG)
    features, quality = _baseline_features(observations, DEFAULT_CONFIG)
    by_timestamp = {
        row.timestamp: (row.co_ma, row.co2_ma)
        for row in features.itertuples(index=False)
    }
    rows = list(read_csv_rows(dataset, BASELINE_FIELDS))
    for row in rows:
        timestamp = parse_utc(row["timestamp"], "timestamp")
        row["co_ma"], row["co2_ma"] = by_timestamp.get(timestamp, (None, None))
    timeline = PlotTimeline.from_rows(rows, gap_seconds)
    session = identity["session_id"]
    counts = Counter(reading.co_frame_state or "UNKNOWN" for reading in observations)
    figures = [_gas_figure(session, rows, timeline, gas) for gas in ("co", "co2")]
    interval = read_json(manifest_path(dataset))["sampling_interval_seconds"]
    figures.append(_sampling_figure(session, "SENSOR", rows, interval, timeline))
    audit = {
        **identity, **quality, "source": "SENSOR", "model_status": "MODEL_UNAVAILABLE",
        "preprocessing_policy_id": CO_FRAME_POLICY_ID, "moving_average_window": DEFAULT_CONFIG.moving_average_window,
        "raw_valid_samples": sum(reading.valid for reading in observations),
        "co_frame_states": dict(counts), "acquisition_gaps": timeline.audit(),
        "sampling_interval_seconds": interval,
    }
    audit["raw_invalid_samples"] = audit["sample_count"] - audit["raw_valid_samples"]
    return figures, audit


def _quality_summary(sessions: list[dict]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Kualitas dan kesiapan fitur", "Status frame CO"))
    identity = [session["session_id"] for session in sessions]
    for index, (field, label) in enumerate((
        ("raw_valid_samples", "Sampel sensor valid"), ("valid_sample_count", "Input Policy B"),
        ("feature_ready_count", "Fitur siap"),
    )):
        counts = [session[field] for session in sessions]
        totals = [session["sample_count"] for session in sessions]
        fig.add_trace(go.Bar(
            x=identity, y=[100 * count / total for count, total in zip(counts, totals)], name=label,
            marker_color=COLORS[index], customdata=list(zip(counts, totals)),
            hovertemplate="%{y:.1f}% (%{customdata[0]}/%{customdata[1]})<extra>%{fullData.name}</extra>",
        ), row=1, col=1)
    for index, state in enumerate(sorted({state for session in sessions for state in session["co_frame_states"]})):
        fig.add_trace(go.Bar(x=identity, y=[session["co_frame_states"].get(state, 0) for session in sessions],
                             name=state, marker_color=COLORS[(index + 3) % len(COLORS)]), row=1, col=2)
    fig.update_yaxes(title_text="%", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Jumlah siklus", row=1, col=2)
    fig.update_layout(barmode="group")
    return _layout(fig, "Kualitas baseline SENSOR per sesi", height=510)


def generate_baseline_report(
    registry: Path, output: Path, *, gap_seconds: float = DEFAULT_GAP_SECONDS,
    static_formats: tuple[str, ...] = (),
) -> Path:
    if any(extension not in ("png", "svg") for extension in static_formats):
        raise ValueError("Format ekspor statis harus png atau svg")
    config = _visualization_config(gap_seconds, static_formats)
    verified = verify_registry(registry)
    archive = {}
    figures, audits = [], []
    for record in verified["datasets"]:
        if (record["status"], record["role"]) != ("VERIFIED", "TRAINING"):
            continue
        dataset = registry.parent / record["filename"]
        checksum = dataset.with_suffix(".sha256")
        archive[dataset] = record["sha256"]
        archive[manifest_path(dataset)] = record["manifest_sha256"]
        archive[checksum] = sha256_file(checksum)
        charts, audit = baseline_session_figures(dataset, gap_seconds)
        audit.update(manifest_sha256=record["manifest_sha256"], checksum_file_sha256=archive[checksum])
        figures.extend(charts)
        audits.append(audit)
    if not audits:
        raise ValueError("Registry does not contain verified training baselines")
    output.mkdir(parents=True, exist_ok=False)
    (output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    sections, warnings = _figure_gallery(output, [*figures, _quality_summary(audits)], tuple(dict.fromkeys(static_formats)))
    audit_rows = "".join(
        f"<li>{escape(audit['session_id'])} · {audit['sample_count']} sampel · "
        f"{audit['feature_ready_count']} fitur siap · {audit['acquisition_gaps']['count']} jeda, "
        f"{audit['acquisition_gaps']['total_seconds']:.3f} detik total</li>" for audit in audits
    )
    (output / "report.html").write_text(
        "<!doctype html><html lang='id'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>Visualisasi Baseline SENSOR</title><script src='plotly.min.js'></script>"
        "<style>body{margin:2rem auto;max-width:1400px;padding:0 1rem;font:16px Arial;color:#172536}"
        "figure{margin:1rem 0}</style></head><body><main><h1>Visualisasi Baseline SENSOR</h1>"
        f"<p>MA5 dihitung per sesi dengan Policy B. Garis terputus pada jeda di atas {gap_seconds:g} detik. "
        "Model unavailable untuk visualisasi baseline.</p>"
        f"<ul>{audit_rows}</ul><p><a href='baseline-audit.json'>Audit per sesi (JSON)</a></p>"
        + "".join(sections)
        + "".join(f"<p>{escape(warning)}</p>" for warning in warnings) + "</main></body></html>",
        encoding="utf-8",
    )
    write_new_json(output / "baseline-audit.json", {"visualization": config, "sessions": audits})
    if sha256_file(registry) != verified["registry_sha256"] or any(
        sha256_file(path) != digest for path, digest in archive.items()
    ):
        raise ValueError("Baseline or registry changed during report generation")
    seal_evaluation(output, "baseline-report", {
        "visualization": config, "preprocessing_policy_id": CO_FRAME_POLICY_ID,
    }, {}, dataset_registry=verified["registry_sha256"], baselines={
        audit["session_id"]: {key: audit[key] for key in ("sha256", "manifest_sha256", "checksum_file_sha256")}
        for audit in audits
    })
    for warning in warnings:
        print(warning)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path(OFFICIAL_REGISTRY))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gap-seconds", type=float, default=DEFAULT_GAP_SECONDS)
    parser.add_argument("--static", choices=("png", "svg"), action="append", default=[])
    args = parser.parse_args()
    try:
        output = generate_baseline_report(args.registry, args.output_dir, gap_seconds=args.gap_seconds,
                                          static_formats=tuple(args.static))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(output / "report.html")


if __name__ == "__main__":
    main()
