"""Build BAB 6 figures and research tables from saved evaluation artifacts."""

from __future__ import annotations
from .scenario_correction import effective_scenario

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from html import escape
from itertools import zip_longest
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from . import offline_evaluation as classification
from . import performance_evaluation as performance
from . import telegram_evaluation as telegram
from .experiment_logging import EXPERIMENT_FIELDS
from .ground_truth import (
    LABEL_FIELDS, Interval, if_exclusion_reasons, label_paths, match_sample_intervals, parse_boolean, parse_utc,
    read_csv_rows, read_trial_intervals, read_trial_manifest,
)
from .provenance import OUTPUT_PROVENANCE, seal_evaluation, sha256_file, verify_evaluation

COLORS = ("#176b9c", "#ba5617", "#19816c", "#7d4a99", "#8b2635", "#526175")
DEFAULT_GAP_SECONDS = 3.0
EXPORT_WIDTH = 1500
PNG_SCALE = 2
METRICS = (
    ("accuracy", "Akurasi"), ("precision", "Presisi"), ("recall", "Recall"), ("f1_score", "F1-Score"),
    ("false_alarm_rate", "False Alarm Rate"), ("specificity", "Spesifisitas"),
    ("evaluation_coverage", "Cakupan evaluasi"),
)
STAGE_LABELS = dict(zip(performance.STAGES, ("Preprocessing", "Inferensi batch", "Evaluasi status", "Total pemrosesan")))
STATUS_LABELS = {
    "DETECTED": "Terdeteksi", "MISSED": "Tidak terdeteksi", "EARLY_WARNING_AVAILABLE": "Peringatan dini tersedia",
    "NO_EARLY_WARNING": "Tanpa peringatan dini", "NO_THRESHOLD_CROSSING": "Tanpa crossing",
    "REFERENCE_UNAVAILABLE": "Referensi tidak tersedia", "INVALID_EVENT": "Event tidak valid",
    "INVALID_GROUND_TRUTH": "Ground truth ambigu", "MODEL_UNAVAILABLE": "Model tidak tersedia",
    "INSUFFICIENT_DATA": "Cakupan keputusan tidak cukup",
    "INSUFFICIENT_DECISION_DATA": "Waktu keputusan peringatan tidak cukup",
    "REFERENCE_CROSSING": "Crossing referensi", "OPERATIONAL_CROSSING": "Crossing operasional",
    "UNAVAILABLE": "Basis crossing tidak tersedia",
}
CLASS_FILES = {
    "metrics_per_trial": classification.METRIC_FIELDS,
    "metrics_per_scenario": classification.METRIC_FIELDS,
    "metrics_overall": classification.METRIC_FIELDS,
    "confusion_matrix": classification.CONFUSION_FIELDS,
    "data_quality": classification.QUALITY_FIELDS,
}
PERF_FILES = {
    "detection_latency_per_event": performance.DETECTION_FIELDS,
    "detection_latency_summary": performance.DETECTION_SUMMARY_FIELDS,
    "early_warning_per_event": performance.WARNING_FIELDS,
    "early_warning_summary": performance.WARNING_SUMMARY_FIELDS,
    "computation_time_per_trial": performance.COMPUTATION_FIELDS,
    "computation_time_per_scenario": performance.COMPUTATION_FIELDS,
    "computation_time_overall": performance.COMPUTATION_FIELDS,
    "sampling_performance": performance.SAMPLING_FIELDS,
    "deadline_cycles": performance.DEADLINE_CYCLE_FIELDS,
}
TABLES = (
    ("confusion_matrix", "Matriks konfusi", ("confusion_matrix",)),
    ("classification_metrics", "Metrik klasifikasi", ("metrics_per_trial", "metrics_per_scenario", "metrics_overall")),
    ("detection_latency", "Latensi deteksi", ("detection_latency_per_event", "detection_latency_summary")),
    ("early_warning", "Waktu ancang peringatan dini", ("early_warning_per_event", "early_warning_summary")),
    ("computation_time", "Waktu komputasi", ("computation_time_per_trial", "computation_time_per_scenario", "computation_time_overall")),
    ("sampling_performance", "Performa sampling", ("sampling_performance",)),
    ("data_quality", "Kualitas data", ("data_quality",)),
)


@dataclass
class ReportTrial:
    path: Path
    manifest: dict
    classification_group: str
    performance_group: str
    classification_status: dict
    performance_status: dict
    rows: list[dict[str, str]] = field(default_factory=list)
    label_revision: int = 1
    intervals: list[Interval] = field(default_factory=list)

    @property
    def identity(self) -> str:
        return self.manifest["trial_id"]


@dataclass
class ReportData:
    trials: dict[str, ReportTrial]
    records: dict[str, list[dict[str, str]]]
    inputs: dict = field(default_factory=dict)
    upstream: dict = field(default_factory=dict)
    label_revision: int = 1
    gap_seconds: float = DEFAULT_GAP_SECONDS
    telegram_summary: list[dict] = field(default_factory=list)
    telegram_details: list[dict] = field(default_factory=list)
    telegram_inputs: dict = field(default_factory=dict)


def _summary_index(path: Path, schema: str, *, classify: bool) -> dict:
    with path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    version = "1.0" if classify else performance.PERFORMANCE_SCHEMA_VERSION
    if not isinstance(summary, dict) or summary.get(schema) != version or not isinstance(summary.get("trials"), list):
        raise ValueError(f"Skema ringkasan tidak didukung: {path}")
    index = {}
    for row in summary["trials"]:
        subject = row.get("manifest", {}) if classify and isinstance(row, dict) else row
        trial_id = subject.get("trial_id") if isinstance(subject, dict) else None
        if not isinstance(trial_id, str) or trial_id in index or type(row.get("included")) is not bool:
            raise ValueError(f"Identitas trial tidak valid atau duplikat pada {path}")
        index[trial_id] = row
    return index


def _text(value) -> str:
    return "" if value is None else str(value)


def _sample_rows(trial: ReportTrial, temporal: list[dict], warnings: list[dict]) -> list[dict]:
    if not trial.performance_status["included"]:
        return []
    raw = read_csv_rows(trial.path / "samples.csv", EXPERIMENT_FIELDS)
    event_file, labeled_path, _ = label_paths(trial.path, trial.label_revision)
    labeled = read_csv_rows(labeled_path, EXPERIMENT_FIELDS + LABEL_FIELDS)
    rows = []
    for original, annotated in zip_longest(raw, labeled):
        if original is None or annotated is None or any(original[key] != annotated[key] for key in EXPERIMENT_FIELDS):
            raise ValueError(f"{trial.identity}: samples.csv dan labeled_samples.csv berbeda")
        rows.append(annotated)
    if len(rows) != trial.manifest["sample_count"]:
        raise ValueError(f"{trial.identity}: jumlah sampel berbeda dari manifest")

    event_status = trial.performance_status.get("event_status")
    intervals = []
    ledger_valid = False
    if event_file.is_file():
        try:
            intervals = read_trial_intervals(trial.path, trial.manifest, trial.label_revision)
        except (OSError, ValueError, csv.Error):
            if event_status != "INVALID_EVENT":
                raise
            current_status = "INVALID_EVENT"
        else:
            ledger_valid = True
            current_status = performance.ground_truth_status(intervals)
    else:
        current_status = "REFERENCE_UNAVAILABLE"
    if event_status != current_status:
        raise ValueError(f"{trial.identity}: status ledger event berbeda dari evaluasi Phase 5")
    for row, event in match_sample_intervals(rows, trial.path, trial.manifest, intervals=intervals):
        label = classification.stored_ground_truth(row)
        if ledger_valid:
            classification.validate_event_label(row, label, event)
        parse_boolean(row["valid"], "valid")
        parse_boolean(row["feature_ready"], "feature_ready")

    events = {event.event_id: event for event in intervals if event.label != 0}
    if (
        len(temporal) != 2 * len(events) or len(warnings) != len(events)
        or {(row["event_id"], row["evaluation_type"]) for row in temporal}
        != {(event_id, channel) for event_id in events for channel in performance.CHANNELS}
        or {row["event_id"] for row in warnings} != events.keys()
    ):
        raise ValueError(f"{trial.identity}: daftar event berbeda dari evaluasi Phase 5")
    for row in temporal + warnings:
        event = events[row["event_id"]]
        start = parse_utc(row["event_onset"], "event_onset")
        end = parse_utc(row["event_end"], "event_end")
        expected = event.start, event.end
        basis = "SYNCHRONIZED_UTC"
        if (start, end) != expected or row["time_basis"] != basis or row["label_source"] != event.source or row["affected_gas"] != event.affected_gas:
            raise ValueError(f"{trial.identity}: koordinat atau sumber event berbeda dari Phase 5")
        if "crossing_basis" in row and event.reference_crossing is not None and (
            row["crossing_basis"] != "REFERENCE_CROSSING"
            or parse_utc(row["threshold_crossing_time"], "threshold_crossing_time") != event.reference_crossing
        ):
            raise ValueError(f"{trial.identity}: crossing referensi berbeda dari Phase 5")
        if "crossing_basis" in row and event.reference_crossing is None and (
            row["crossing_basis"] == "REFERENCE_CROSSING" and row["threshold_crossing_time"]
        ):
            raise ValueError(f"{trial.identity}: crossing referensi Phase 5 tidak ada pada ledger")
    trial.intervals = intervals
    return rows


def _verify_record(row: dict, trials: dict[str, ReportTrial], group_members: dict, *, classify: bool, quality: bool) -> None:
    group_key = "group_id" if classify else "performance_group_id"
    members = group_members.get(row[group_key], [])
    scope = row["scope"]
    if scope == "trial" and row["trial_id"] in trials:
        members = [trials[row["trial_id"]]] if trials[row["trial_id"]] in members else []
    elif scope == "scenario" and not row["trial_id"]:
        members = [trial for trial in members if effective_scenario(trial.manifest) == row["scenario_id"]]
    elif scope != "overall" or row["trial_id"] or row["scenario_id"]:
        members = []
    if not quality:
        members = [trial for trial in members if (
            trial.classification_status if classify else trial.performance_status
        )["included"]]
    if not members or row["trial_count"] != str(len(members)):
        raise ValueError("Identitas, cakupan, atau jumlah trial pada tabel evaluasi tidak sesuai")
    trial = members[0]
    manifest = trial.manifest
    expected = {"source": manifest["source"], "model_sha256": _text(manifest.get("model_sha256"))}
    if scope == "trial":
        expected["scenario_id"] = effective_scenario(manifest)
    if classify:
        if json.loads(row["configuration_json"]) != compatibility_config(trial):
            raise ValueError("Konfigurasi tabel klasifikasi tidak sesuai dengan manifest")
        if quality and parse_boolean(row["included"], "included") != trial.classification_status["included"]:
            raise ValueError("Kualitas data tidak sesuai dengan ringkasan klasifikasi")
    else:
        expected.update(classification_group_id=trial.classification_group, os=_text(manifest.get("os")),
                        hardware_platform=_text(manifest.get("hardware_platform")))
    if any(row[key] != value for key, value in expected.items()):
        raise ValueError("Identitas tabel evaluasi tidak sesuai dengan manifest")


def compatibility_config(trial: ReportTrial) -> dict:
    return {key: trial.manifest.get(key) for key in classification.CONFIG_FIELDS}


def load_report_data(trial_dirs: list[Path], classification_dir: Path, performance_dir: Path) -> ReportData:
    upstream = {kind: sha256_file(folder / OUTPUT_PROVENANCE)
                for kind, folder in (("classification", classification_dir), ("performance", performance_dir))
                if (folder / OUTPUT_PROVENANCE).is_file()}
    cls_seal = verify_evaluation(classification_dir, "classification")
    perf_seal = verify_evaluation(performance_dir, "performance")
    if (perf_seal["configuration"].get("event_eligibility") != performance.EVENT_ELIGIBILITY
            or perf_seal["configuration"].get("performance_schema_version") != performance.PERFORMANCE_SCHEMA_VERSION
            or perf_seal["configuration"].get("cycle_timing") != performance.TIMING_POLICY):
        raise ValueError("Incompatible performance event eligibility, cycle timing or output schema")
    inputs = cls_seal["trials"]
    revision = cls_seal["configuration"].get("label_revision")
    if inputs != perf_seal["trials"] or revision != perf_seal["configuration"].get("label_revision"):
        raise ValueError("Classification and performance provenance disagree on inputs or label revision")
    classification.verify_evaluation_inputs(trial_dirs, inputs, revision)
    cls_index = _summary_index(classification_dir / "evaluation_summary.json", "evaluation_schema_version", classify=True)
    perf_index = _summary_index(performance_dir / "performance_summary.json", "performance_schema_version", classify=False)
    trials = {}
    seen = set()
    group_maps = [defaultdict(list), defaultdict(list)]
    configurations = ({}, {})
    for path in trial_dirs:
        manifest = read_trial_manifest(path)
        trial_id = manifest["trial_id"]
        if trial_id.casefold() in seen:
            raise ValueError(f"Trial duplikat: {trial_id}")
        seen.add(trial_id.casefold())
        cls, perf = cls_index.get(trial_id), perf_index.get(trial_id)
        group, config = classification.compatibility_group(manifest)
        perf_group = performance.performance_group_id(manifest, group)
        configurations[0][group] = config
        configurations[1][perf_group] = config
        if cls is None or cls.get("manifest") != manifest or cls.get("group_id") != group:
            raise ValueError(f"{trial_id}: manifest atau grup tidak sesuai dengan ringkasan Phase 4")
        expected = {
            key: manifest.get(key) for key in ("source", "scenario_id", "sample_count", "trial_status",
                                              "model_sha256", "os", "hardware_platform")
        }
        expected.update(configuration=config, classification_group_id=group, performance_group_id=perf_group)
        if perf is None or any(perf.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{trial_id}: identitas atau konfigurasi tidak sesuai dengan ringkasan Phase 5")
        trial = ReportTrial(path, manifest, group, perf_group, cls, perf, label_revision=revision)
        trials[trial_id] = trial
        group_maps[0][group].append(trial)
        group_maps[1][perf_group].append(trial)
    if not trials or trials.keys() != cls_index.keys() or trials.keys() != perf_index.keys():
        raise ValueError("Daftar trial harus sama dengan kedua ringkasan evaluasi")
    for seal, configuration in zip((cls_seal, perf_seal), configurations):
        if seal["configuration"].get("groups") != configuration:
            raise ValueError("Evaluation provenance group configuration mismatch")
    records = {}
    for position, (folder, files) in enumerate(((classification_dir, CLASS_FILES), (performance_dir, PERF_FILES))):
        for name, fields in files.items():
            path = folder / f"{name}.csv"
            if name.startswith("metrics_"):
                with path.open(newline="", encoding="utf-8-sig") as source:
                    header = tuple(next(csv.reader(source), ()))
                legacy = tuple(key for key in fields if key not in ("specificity", "specificity_denominator"))
                if header == legacy:
                    rows = list(read_csv_rows(path, legacy))
                    for row in rows:
                        denominator = int(row["tn"]) + int(row["fp"])
                        row["specificity_denominator"] = str(denominator)
                        row["specificity"] = str(int(row["tn"]) / denominator) if denominator else ""
                else:
                    rows = list(read_csv_rows(path, fields))
            else:
                rows = list(read_csv_rows(path, fields))
            for row in rows:
                _verify_record(row, trials, group_maps[position], classify=position == 0, quality=name == "data_quality")
            records[name] = rows
    events = defaultdict(list)
    warnings = defaultdict(list)
    for row in records["detection_latency_per_event"]:
        events[row["trial_id"]].append(row)
    for row in records["early_warning_per_event"]:
        if row["event_id"]:
            warnings[row["trial_id"]].append(row)
    for trial in trials.values():
        trial.rows = _sample_rows(trial, events[trial.identity], warnings[trial.identity])
    return ReportData(trials, records, inputs, upstream, revision)


def _number(value) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _layout(fig: go.Figure, title: str, *, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white", title={"text": title, "x": 0.02}, font={"family": "Arial, sans-serif", "size": 14},
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        height=height, colorway=COLORS, margin={"t": 90, "b": 60, "l": 75, "r": 30},
        legend={"orientation": "h", "y": -0.10},
    )
    return fig


def _empty(fig: go.Figure) -> go.Figure:
    fig.add_annotation(text="N/A — data tidak tersedia", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    return fig


def _gap_threshold(seconds: float) -> float:
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Visualization gap threshold must be finite and positive")
    return seconds


@dataclass(frozen=True)
class PlotTimeline:
    timestamps: tuple[datetime, ...]
    gap_seconds: float = DEFAULT_GAP_SECONDS

    @classmethod
    def from_rows(cls, rows, gap_seconds: float = DEFAULT_GAP_SECONDS):
        return cls(tuple(parse_utc(row["timestamp"], "timestamp") for row in rows), _gap_threshold(gap_seconds))

    @property
    def breaks(self) -> dict[int, float]:
        return {index: duration for index, (start, end) in
                enumerate(zip(self.timestamps, self.timestamps[1:]), 1)
                if (duration := (end - start).total_seconds()) > self.gap_seconds}

    def audit(self) -> dict:
        gaps = self.breaks
        return {
            "count": len(gaps), "total_seconds": sum(gaps.values()),
            "maximum_seconds": max(gaps.values(), default=None),
            "intervals": [
                {"previous_timestamp_utc": self.timestamps[index - 1].isoformat(),
                 "next_timestamp_utc": self.timestamps[index].isoformat(), "duration_seconds": duration}
                for index, duration in gaps.items()
            ],
        }

    def split(self, values) -> tuple[list, list]:
        breaks = self.breaks
        x, y = [], []
        for index, (stamp, value) in enumerate(zip(self.timestamps, values, strict=True)):
            if index in breaks:
                x.append(stamp)
                y.append(None)
            x.append(stamp)
            y.append(value)
        return x, y


def _line(fig, timeline: PlotTimeline, values, name, row, color, *, shape="linear"):
    x, y = timeline.split(values)
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines+markers", name=name, connectgaps=False,
        line={"color": color, "shape": shape}, marker={"size": 4},
    ), row=row, col=1)


def _gas_figure(identity: str, rows, timeline: PlotTimeline, gas: str, threshold=None) -> go.Figure:
    name = "CO" if gas == "co" else "CO₂"
    fig = make_subplots()
    raw = [
        _number(row[f"{gas}_ppm"]) if parse_boolean(row.get(f"{gas}_valid") or row["valid"], f"{gas}_valid") else None
        for row in rows
    ]
    average = [_number(row[f"{gas}_ma"]) if parse_boolean(row["valid"], "valid") else None for row in rows]
    if rows:
        _line(fig, timeline, raw, f"{name} mentah", 1, COLORS[0])
        _line(fig, timeline, average, f"Moving Average {name}", 1, COLORS[2])
    if not any(value is not None for value in raw + average):
        _empty(fig)
    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color=COLORS[4],
                      annotation_text=f"Ambang {threshold:g} ppm", row=1, col=1)
    fig.update_xaxes(title_text="Waktu pengukuran (UTC)")
    fig.update_yaxes(title_text=f"{name} (ppm)")
    return _layout(fig, f"Konsentrasi {name} · {escape(identity)}", height=475)


def _score_regions(fig, scores: list, row: int) -> None:
    finite = [score for score in scores if score is not None]
    if finite:
        low, high = min(0, *finite), max(0, *finite)
        padding = (high - low) * 0.08 or 0.05
        fig.add_hrect(y0=low - padding, y1=0, fillcolor="#fbe9e6", opacity=0.55,
                      line_width=0, layer="below", row=row, col=1)
        fig.add_hrect(y0=0, y1=high + padding, fillcolor="#e6f2ed", opacity=0.55,
                      line_width=0, layer="below", row=row, col=1)
        fig.update_yaxes(range=[low - padding, high + padding], row=row, col=1)
    label = "Batas keputusan 0 · Normal ≥ 0 · Anomali < 0"
    fig.add_hline(y=0, line_dash="dash", line_color="#324250", annotation_text=label,
                  annotation_position="top left", row=row, col=1)


def _trial_figure(trial: ReportTrial, detections: list[dict], warnings: list[dict],
                  timeline: PlotTimeline | None = None) -> go.Figure:
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.065, subplot_titles=(
        "Skor Isolation Forest", "Ground truth independen dan prediksi IF",
        "Status keselamatan operasional", "Kualitas sensor, model, dan fitur", "Penanda event",
    ))
    rows = trial.rows
    if not rows:
        return _layout(_empty(fig), f"Linimasa {trial.identity}", height=1030)
    timeline = timeline or PlotTimeline.from_rows(rows)
    timestamps = timeline.timestamps
    eligible = [not if_exclusion_reasons(row, trial.manifest, 0) for row in rows]
    scores = [_number(row["anomaly_score"]) if ok else None for row, ok in zip(rows, eligible)]
    _line(fig, timeline, scores, "Skor anomali", 1, COLORS[3])
    _score_regions(fig, scores, 1)
    if not any(score is not None for score in scores):
        fig.add_annotation(text="Skor IF N/A", x=0.5, y=0.2, xref="x domain", yref="y domain",
                           showarrow=False, row=1, col=1)
    fig.update_yaxes(title_text="decision_function", row=1, col=1)
    for interval in trial.intervals:
        if interval.label == 1:
            for panel in (1, 2):
                fig.add_vrect(x0=interval.start, x1=interval.end, line_width=0,
                              fillcolor=COLORS[1], opacity=0.14, layer="below", row=panel, col=1)
    labels = [_number(row["ground_truth"]) if trial.intervals else None for row in rows]
    _line(fig, timeline, labels, "Ground truth", 2, COLORS[2], shape="hv")
    prediction = [int(row["if_prediction"] == "-1") if ok else None for row, ok in zip(rows, eligible)]
    fig.add_trace(go.Scatter(x=timestamps, y=prediction, mode="markers", name="Prediksi IF",
                             marker={"color": COLORS[3], "symbol": "x", "size": 7}), row=2, col=1)
    anomalies = [(stamp, score) for stamp, score, value in zip(timestamps, scores, prediction)
                 if value == 1 and score is not None]
    fig.add_trace(go.Scatter(x=[stamp for stamp, _ in anomalies], y=[score for _, score in anomalies],
                             name="Prediksi anomali valid", mode="markers",
                             marker={"color": COLORS[4], "symbol": "diamond", "size": 8}), row=1, col=1)
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Normal", "Anomali"], row=2, col=1)
    statuses = ["NORMAL", "EARLY WARNING", "THRESHOLD ALERT", "SENSOR ERROR"]
    status_values = {status: index for index, status in enumerate(statuses)}
    _line(fig, timeline, [status_values.get(row["safety_status"]) for row in rows],
          "Status operasional", 3, COLORS[5], shape="hv")
    fig.update_yaxes(tickvals=list(status_values.values()),
                     ticktext=["Normal", "Waspada", "Bahaya", "Galat sensor"], row=3, col=1)

    quality = {
        "Sensor": ["Valid" if parse_boolean(row["valid"], "valid") else "Invalid" for row in rows],
        "Model": ["Tersedia" if trial.manifest.get("model_status") == row["model_status"] == "READY"
                  else "MODEL_UNAVAILABLE" for row in rows],
        "Fitur": ["Siap" if parse_boolean(row["feature_ready"], "feature_ready") else "Belum siap" for row in rows],
    }
    for name, states in quality.items():
        for state in dict.fromkeys(states):
            fig.add_trace(go.Scatter(
                x=[stamp for stamp, current in zip(timestamps, states) if state == current],
                y=[name] * states.count(state), mode="markers", name=f"{name} · {state}",
                marker={"color": COLORS[2] if state in ("Valid", "Tersedia", "Siap") else COLORS[4], "size": 6},
            ), row=4, col=1)

    marks = defaultdict(list)
    for item in detections:
        if not item["event_id"]:
            continue
        if item["evaluation_type"] == "IF":
            marks["Onset independen"].append((parse_utc(item["event_onset"], "event_onset"), item["event_id"]))
        if item["status"] == "DETECTED" and item["detection_time"]:
            stamp = parse_utc(item["detection_time"], "detection_time")
            name = "Deteksi IF" if item["evaluation_type"] == "IF" else "Deteksi operasional"
            marks[name].append((stamp, item["event_id"]))
            if name == "Deteksi IF":
                fig.add_shape(type="line", x0=stamp, x1=stamp, y0=0, y1=1, yref="y domain",
                              line={"color": COLORS[4], "dash": "dot"}, row=1, col=1)
    for item in warnings:
        if item["first_early_warning_time"]:
            marks["Peringatan dini"].append((parse_utc(item["first_early_warning_time"], "warning"), item["event_id"]))
        if item["threshold_crossing_time"]:
            marks[STATUS_LABELS[item["crossing_basis"]]].append(
                (parse_utc(item["threshold_crossing_time"], "crossing"), item["event_id"])
            )
    styles = (
        ("Onset independen", "triangle-up", COLORS[1]), ("Deteksi IF", "diamond", COLORS[4]),
        ("Deteksi operasional", "square", COLORS[5]), ("Peringatan dini", "circle", COLORS[2]),
        ("Crossing referensi", "x", COLORS[0]), ("Crossing operasional", "cross", COLORS[3]),
    )
    for kind, symbol, color in styles:
        if points := marks[kind]:
            fig.add_trace(go.Scatter(x=[x for x, _ in points], y=[kind] * len(points), mode="markers", name=kind,
                                     text=[escape(event_id) for _, event_id in points],
                                     hovertemplate="%{text}<br>%{x}<extra>%{fullData.name}</extra>",
                                     marker={"symbol": symbol, "size": 10, "color": color}), row=5, col=1)
    fig.update_xaxes(title_text="Waktu (UTC)", row=5, col=1)
    return _layout(fig, f"Linimasa {trial.identity} · {effective_scenario(trial.manifest)}", height=1160)


def _scope_label(row: dict, group_key: str) -> str:
    name = row["trial_id"] or row["scenario_id"] or "Gabungan"
    return f"{name} · {row[group_key][:8]}"


def _scope_title(scope: str) -> str:
    return {"trial": "Trial", "scenario": "Skenario", "overall": "Grup"}[scope]


def _classification_figures(data: ReportData, channel: str) -> list[go.Figure]:
    rows = [row for file in ("metrics_per_trial", "metrics_per_scenario", "metrics_overall")
            for row in data.records[file] if row["evaluation_type"] == channel]
    metric_rows = math.ceil(len(METRICS) / 2)
    fig = make_subplots(rows=metric_rows, cols=2, subplot_titles=[label for _, label in METRICS],
                        vertical_spacing=0.12)
    header = "Isolation Forest" if channel == "IF" else "Peringatan operasional"
    if not rows:
        return [
            _layout(_empty(fig), f"Klasifikasi · {header}", height=780),
            _layout(_empty(go.Figure()), f"Matriks konfusi · {header}"),
        ]
    for index, (metric, label) in enumerate(METRICS):
        panel, col = divmod(index, 2)
        for scope_index, scope in enumerate(("trial", "scenario", "overall")):
            members = [row for row in rows if row["scope"] == scope]
            x = [_scope_label(row, "group_id") for row in members]
            values = [float(row[metric]) * 100 if row[metric] else None for row in members]
            color = COLORS[scope_index]
            fig.add_trace(go.Bar(x=x, y=values, name=_scope_title(scope), marker_color=color,
                                 legendgroup=scope, showlegend=index == 0, hovertemplate="%{y:.2f}%<extra></extra>"),
                          row=panel + 1, col=col + 1)
            for item, value in zip(x, values):
                if value is None:
                    fig.add_annotation(x=item, y=0, text="N/A", yanchor="bottom", showarrow=False,
                                       font={"color": color, "size": 11}, row=panel + 1, col=col + 1)
        fig.update_yaxes(range=[0, 105], title_text="%", row=panel + 1, col=col + 1)
    fig.update_layout(barmode="group")
    matrices = [row for row in data.records["confusion_matrix"]
                if row["evaluation_type"] == channel]
    matrix_fig = go.Figure()
    if not matrices:
        _empty(matrix_fig)
    names = [f"{_scope_title(row['scope'])} · {_scope_label(row, 'group_id')} · "
             + (f"n={row['eligible_samples']}" if int(row["eligible_samples"]) else "N/A (n=0)")
             for row in matrices]
    for index, row in enumerate(matrices):
        z = ([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
             if int(row["eligible_samples"]) else [[None, None], [None, None]])
        matrix_fig.add_trace(go.Heatmap(
            z=z, x=["Normal", "Anomali"], y=["Normal", "Anomali"], texttemplate="%{z}",
            colorscale="Blues", zmin=0, visible=index == 0,
            hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>Jumlah %{z}<extra></extra>",
        ))
    if names:
        captions = [{"text": name, "x": 0, "y": -0.23, "xref": "paper", "yref": "paper",
                     "xanchor": "left", "showarrow": False} for name in names]
        matrix_fig.update_layout(updatemenus=[{"x": 0.0, "y": 1.13, "buttons": [
            {"label": name, "method": "update", "args": [
                {"visible": [index == j for j in range(len(names))]}, {"annotations": [captions[index]]},
            ]}
            for index, name in enumerate(names)
        ]}], annotations=[captions[0]])
    matrix_fig.update_yaxes(autorange="reversed", title="Ground truth")
    matrix_fig.update_xaxes(title="Prediksi")
    return [_layout(fig, f"Metrik klasifikasi · {header}", height=860),
            _layout(matrix_fig, f"Matriks konfusi · {header}", height=470)]


def _point_series(fig, rows, key, name, x_label, panel, color, *, percentage=False, col=1):
    x, y = [], []
    for row in rows:
        value = _number(row[key])
        if value is not None:
            x.append(x_label(row))
            y.append(value * 100 if percentage else value)
    if x:
        suffix = "%" if percentage else ""
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker={"size": 8, "color": color}, name=name,
                                 hovertemplate="%{x}<br>%{y:.2f}" + suffix + "<extra>%{fullData.name}</extra>"),
                      row=panel, col=col)


def _temporal_figure(data: ReportData, trial: ReportTrial) -> go.Figure:
    def read(name: str) -> list[dict]:
        return [row for row in data.records[name] if row["performance_group_id"] == trial.performance_group]

    fig = make_subplots(rows=3, cols=2, vertical_spacing=0.16, subplot_titles=(
        "Latensi per event", "Rerata latensi per skenario", "Tingkat deteksi event", "Lead time per event",
        "Proporsi peringatan dini", "Hasil event dan ketersediaan referensi",
    ))
    latency = read("detection_latency_per_event")
    latency_summary = read("detection_latency_summary")
    warning = read("early_warning_per_event")
    warning_summary = read("early_warning_summary")
    def event_name(row):
        return f"{row['trial_id']} / {escape(row['event_id'] or 'ledger')}"

    def level(row):
        return row["scenario_id"] or "Gabungan"

    def trial_status_name(row):
        return f"{_scope_title(row['scope'])} · {row['trial_id'] or level(row)}"

    for index, channel in enumerate(("IF", "OPERATIONAL")):
        name = "IF" if channel == "IF" else "Operasional"
        events = [row for row in latency if row["evaluation_type"] == channel]
        summaries = [row for row in latency_summary if row["evaluation_type"] == channel]
        _point_series(fig, [row for row in events if row["status"] == "DETECTED"],
                      "detection_latency_s", name, event_name, 1, COLORS[index])
        _point_series(fig, [row for row in summaries if row["scope"] == "scenario"], "mean", name, level, 1,
                      COLORS[index], col=2)
        _point_series(fig, summaries, "event_detection_rate", name,
                      lambda row: f"{trial_status_name(row)}<br>{row['detected_events']}/{row['eligible_events']} layak "
                                  f"({row['total_ground_truth_events']} event)", 2,
                      COLORS[index], percentage=True)
        for status in ("MISSED", "MODEL_UNAVAILABLE", "INSUFFICIENT_DATA"):
            points = [event_name(row) for row in events if row["status"] == status]
            if points:
                label = f"{STATUS_LABELS[status]} ({name})"
                fig.add_trace(go.Scatter(x=points, y=[label] * len(points), mode="markers", name=label,
                                         marker={"color": COLORS[index], "symbol": "x", "size": 9}), row=3, col=2)
    for index, basis in enumerate(("REFERENCE_CROSSING", "OPERATIONAL_CROSSING")):
        name = STATUS_LABELS[basis]
        _point_series(fig, [row for row in warning if row["crossing_basis"] == basis],
                      "early_warning_lead_time_s", name, event_name, 2, COLORS[index + 2], col=2)
        _point_series(fig, [row for row in warning_summary if row["crossing_basis"] == basis], "early_warning_rate",
                      name, lambda row: f"{trial_status_name(row)}<br>{row['early_warning_events']}/"
                                        f"{int(row['threshold_crossing_events']) - int(row['insufficient_decision_events'])} layak",
                      3, COLORS[index + 2], percentage=True)
    for index, status in enumerate(("EARLY_WARNING_AVAILABLE", "NO_EARLY_WARNING", "NO_THRESHOLD_CROSSING",
                                    "REFERENCE_UNAVAILABLE", "INVALID_EVENT", "INVALID_GROUND_TRUTH",
                                    "INSUFFICIENT_DECISION_DATA")):
        events = [event_name(row) for row in warning if row["status"] == status]
        if status == "REFERENCE_UNAVAILABLE":
            events.extend(f"{item.identity} / ledger" for item in data.trials.values()
                          if item.performance_group == trial.performance_group and
                          item.performance_status.get("event_status") == status)
        if events:
            label = STATUS_LABELS[status]
            fig.add_trace(go.Scatter(x=events, y=[label] * len(events), mode="markers", name=label,
                                     marker={"color": COLORS[index % len(COLORS)], "size": 8}), row=3, col=2)
    for row, col in ((1, 1), (1, 2), (2, 2)):
        fig.update_yaxes(title_text="detik", row=row, col=col)
    for row, col in ((2, 1), (3, 1)):
        fig.update_yaxes(title_text="%", range=[0, 105], row=row, col=col)
    return _layout(fig if fig.data else _empty(fig), f"Performa temporal · {_platform_label(trial)}", height=880)


def _platform_label(trial: ReportTrial) -> str:
    manifest = trial.manifest
    return (f"{escape(manifest.get('os') or 'OS N/A')} · "
            f"{escape(manifest.get('hardware_platform') or 'Hardware N/A')} · {trial.performance_group[:8]}")


def _computation_figure(trials: list[ReportTrial], records: list[dict]) -> go.Figure:
    representative = trials[0]
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Distribusi durasi per tahap", "Mean, median, P95, dan maksimum",
        "Inferensi batch terhadap jumlah fitur siap", "Total pemrosesan terhadap panjang riwayat",
    ), vertical_spacing=0.18)
    for index, (stage, title) in enumerate(STAGE_LABELS.items()):
        values = [number for trial in trials for row in trial.rows if (number := _number(row[stage])) is not None]
        if values:
            fig.add_trace(go.Box(y=values, name=title, marker_color=COLORS[index], boxpoints="outliers"), row=1, col=1)
    summary = [row for row in records if row["performance_group_id"] == representative.performance_group and row["count"] != "0"]
    for index, (field, title) in enumerate((("mean", "Mean"), ("median", "Median"), ("p95", "P95"), ("maximum", "Maksimum"))):
        if summary:
            fig.add_trace(go.Bar(x=[f"{STAGE_LABELS[row['stage']]}<br>{row['category']}" for row in summary],
                                 y=[_number(row[field]) for row in summary], name=title, marker_color=COLORS[index],
                                 hovertemplate="%{y:.2f} ms<extra>%{fullData.name}</extra>"), row=1, col=2)
    for col, (predictor, duration, axis_title) in enumerate((
        ("inference_ready_rows", "inference_ms", "Jumlah baris fitur siap"),
        ("history_size", "processing_total_ms", "Jumlah sampel dalam riwayat"),
    ), 1):
        for index, trial in enumerate(trials):
            pairs = [(x, y) for sample in trial.rows
                     if (x := _number(sample[predictor])) is not None and (y := _number(sample[duration])) is not None]
            if pairs:
                x, y = zip(*pairs)
                fig.add_trace(go.Scatter(x=x, y=y, name=trial.identity, mode="markers", legendgroup=trial.identity,
                                         showlegend=col == 1, marker={"size": 6, "color": COLORS[index % len(COLORS)]},
                                         hovertemplate="%{x}<br>%{y:.2f} ms<extra>%{fullData.name}</extra>"), row=2, col=col)
        fig.update_xaxes(title_text=axis_title, row=2, col=col)
    fig.update_yaxes(title_text="ms")
    fig.update_layout(barmode="group")
    return _layout(fig if fig.data else _empty(fig), f"Waktu komputasi · {_platform_label(representative)}", height=850)


def _sampling_figure(identity: str, context: str, rows, target: float, timeline: PlotTimeline) -> go.Figure:
    fig = make_subplots(rows=3, cols=2, subplot_titles=(
        "Interval sampling aktual", "Distribusi interval sampling", "Jitter",
        "Observed overrun", "Durasi akuisisi",
    ), vertical_spacing=0.14, specs=[[{}, {}], [{}, {}], [{"colspan": 2}, None]])
    starts = [_number(row["cycle_start_monotonic"]) for row in rows]
    intervals = [None] + [end - start if end is not None and start is not None else None
                          for start, end in zip(starts, starts[1:])] if starts else []
    jitter = [value - target if value is not None else None for value in intervals]
    ends = [_number(row["cycle_end_monotonic"]) for row in rows]
    acquisition = [(end - start) * 1000 if start is not None and end is not None else None
                   for start, end in zip(starts, ends)]
    for row, col, values, title, color, unit in (
        (1, 1, intervals, "Interval", COLORS[0], "detik"),
        (2, 1, jitter, "Jitter", COLORS[1], "detik"),
        (2, 2, [int(value > 0) if value is not None else None for value in jitter], "Observed overrun", COLORS[4], "Status"),
        (3, 1, acquisition, "Akuisisi", COLORS[2], "ms"),
    ):
        x, y = timeline.split(values) if col == 1 else (timeline.timestamps, values)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers" if col == 1 else "markers", name=title,
                                 connectgaps=False, marker={"size": 5, "color": color}), row=row, col=col)
        fig.update_xaxes(title_text="Waktu pengukuran (UTC)", row=row, col=col)
        fig.update_yaxes(title_text=unit, row=row, col=col)
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Sesuai target", "Melebihi target"], row=2, col=2)
    fig.add_trace(go.Histogram(x=[value for value in intervals if value is not None], marker_color=COLORS[0],
                               name="Distribusi interval"), row=1, col=2)
    fig.update_xaxes(title_text="detik", row=1, col=2)
    fig.update_yaxes(title_text="Jumlah interval", row=1, col=2)
    if not any(value is not None for value in intervals):
        fig.add_annotation(text="N/A — interval tidak tersedia", x=0.5, y=0.5, xref="x domain",
                           yref="y domain", showarrow=False, row=1, col=1)
    else:
        fig.add_hline(y=target, line_dash="dash", annotation_text=f"Target {target:g} detik", row=1, col=1)
        fig.add_vline(x=target, line_dash="dash", row=1, col=2)
    return _layout(fig, f"Sampling {identity} · {context}", height=850)


def build_figures(data: ReportData) -> list[go.Figure]:
    trials = data.trials.values()
    figures = []
    groups = defaultdict(list)
    for trial in trials:
        if trial.performance_status["included"]:
            groups[trial.performance_group].append(trial)
            detections = [row for row in data.records["detection_latency_per_event"] if row["trial_id"] == trial.identity]
            warnings = [row for row in data.records["early_warning_per_event"] if row["trial_id"] == trial.identity]
            timeline = PlotTimeline.from_rows(trial.rows, data.gap_seconds)
            figures.append(_trial_figure(trial, detections, warnings, timeline))
            for gas in ("co", "co2"):
                figures.append(_gas_figure(trial.identity, trial.rows, timeline, gas,
                                            _number(trial.manifest.get(f"{gas}_threshold_ppm"))))
            figures.append(_sampling_figure(trial.identity, _platform_label(trial), trial.rows,
                                              float(trial.manifest["sampling_interval_seconds"]), timeline))
            timing = [row for row in data.records["deadline_cycles"] if row["trial_id"] == trial.identity]
            if timing:
                figures.append(_deadline_figure(trial, timing, timeline))
    for channel in classification.EVALUATION_TYPES:
        figures.extend(_classification_figures(data, channel))
    for members in groups.values():
        figures.append(_temporal_figure(data, members[0]))
        figures.append(_computation_figure(members, data.records["computation_time_overall"]))
        figures.append(_quality_figure(data, members))
        figures.append(_deadline_group_figure(members[0], data.records["sampling_performance"]))
    return figures


def _deadline_figure(trial: ReportTrial, records: list[dict], timeline: PlotTimeline) -> go.Figure:
    fig = make_subplots(rows=3, cols=2, subplot_titles=(
        "Eksekusi siklus dan periode", "Deadline per siklus", "Distribusi keterlambatan deadline",
        "Distribusi keterlambatan mulai", "Slot jadwal yang dilewati", "Antrean slot saat siklus mulai",
    ), vertical_spacing=0.14)
    indexed = {int(row["sample_index"]): row for row in records}
    aligned = [indexed.get(int(row["sample_index"]), {}) for row in trial.rows]
    execution = [_number(row.get("cycle_execution_ms")) for row in aligned]
    start_delay = [_number(row.get("schedule_start_delay_ms")) for row in aligned]
    lateness = [_number(row.get("deadline_lateness_ms")) for row in aligned]
    x, y = timeline.split(execution)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", connectgaps=False,
                             name="Eksekusi siklus", marker_color=COLORS[0]), row=1, col=1)
    target_ms = float(trial.manifest["sampling_interval_seconds"]) * 1000
    fig.add_hline(y=target_ms, line_dash="dash", annotation_text=f"Periode {target_ms:g} ms", row=1, col=1)
    for missed, name, color in (("False", "Deadline terpenuhi", COLORS[2]), ("True", "Deadline terlewat", COLORS[4])):
        stamps = [stamp for stamp, row in zip(timeline.timestamps, aligned) if row.get("deadline_missed") == missed]
        if stamps:
            fig.add_trace(go.Scatter(x=stamps, y=[int(missed == "True")] * len(stamps), mode="markers",
                                     name=name, marker_color=color), row=1, col=2)
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Terpenuhi", "Terlewat"], row=1, col=2)
    fig.add_histogram(x=[value for value in lateness if value is not None], name="Semua siklus layak",
                      marker_color=COLORS[0], opacity=0.65, row=2, col=1)
    fig.add_histogram(x=[value for value in lateness if value is not None and value > 0], name="Miss saja",
                      marker_color=COLORS[4], opacity=0.65, row=2, col=1)
    fig.add_histogram(x=[value for value in start_delay if value is not None], name="Terlambat mulai",
                      marker_color=COLORS[1], row=2, col=2)
    for col, field, name, color in (
        (1, "skipped_sampling_slots", "Slot dilewati", COLORS[5]),
        (2, "backlog_slots_at_start", "Slot tertunda saat mulai", COLORS[3]),
    ):
        fig.add_trace(go.Scatter(x=timeline.timestamps, y=[_number(row.get(field)) for row in aligned],
                                 mode="markers", name=name, marker_color=color), row=3, col=col)
        fig.update_yaxes(title_text="Slot", rangemode="tozero", row=3, col=col)
    for row in (1, 3):
        for col in (1, 2):
            fig.update_xaxes(title_text="Waktu pengukuran (UTC)", row=row, col=col)
    for col in (1, 2):
        fig.update_xaxes(title_text="ms", row=2, col=col)
        fig.update_yaxes(title_text="Siklus", row=2, col=col)
    fig.update_yaxes(title_text="ms", row=1, col=1)
    if not any(value is not None for value in execution):
        _empty(fig)
    fig.update_layout(barmode="overlay")
    return _layout(fig, f"Deadline sampling · {trial.identity}", height=920)


def _deadline_group_figure(trial: ReportTrial, rows: list[dict]) -> go.Figure:
    members = [row for row in rows if row["performance_group_id"] == trial.performance_group
               and row["scope"] in ("scenario", "overall")]
    labels = [f"{row['scenario_id'] or 'Gabungan'}<br>"
              f"{row['deadline_missed_count'] or 'N/A'}/{row['deadline_observations']} layak" for row in members]
    rates = [_number(row["deadline_miss_rate"]) for row in members]
    skipped = [_number(row["skipped_sampling_slots"]) for row in members]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Tingkat deadline miss", "Slot yang dilewati (terverifikasi)"))
    for col, series, name, color, unit, factor in (
        (1, rates, "Deadline miss", COLORS[4], "%", 100),
        (2, skipped, "Slot dilewati", COLORS[5], "Slot", 1),
    ):
        fig.add_trace(go.Bar(x=labels, y=[value * factor if value is not None else None for value in series],
                             name=name, marker_color=color), row=1, col=col)
        for label, value in zip(labels, series):
            if value is None:
                fig.add_annotation(x=label, y=0, text="N/A", showarrow=False, row=1, col=col)
        fig.update_yaxes(title_text=unit, rangemode="tozero", row=1, col=col)
    fig.update_yaxes(range=[0, 105], row=1, col=1)
    return _layout(fig, f"Deadline per skenario · {_platform_label(trial)}", height=460)


def _quality_figure(data: ReportData, trials: list[ReportTrial]) -> go.Figure:
    group = trials[0].performance_group
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sampel valid dan fitur siap", "Cakupan keputusan saat event"))
    for name, field, color in (("Sensor valid", "valid", COLORS[0]), ("Fitur siap", "feature_ready", COLORS[2])):
        counts = [sum(parse_boolean(row[field], field) for row in trial.rows) for trial in trials]
        totals = [len(trial.rows) for trial in trials]
        fig.add_trace(go.Bar(
            x=[trial.identity for trial in trials], y=[100 * n / total if total else None for n, total in zip(counts, totals)],
            name=name, customdata=list(zip(counts, totals)), marker_color=color,
            hovertemplate="%{y:.1f}% (%{customdata[0]}/%{customdata[1]})<extra>%{fullData.name}</extra>",
        ), row=1, col=1)
    for index, channel in enumerate(performance.CHANNELS):
        rows = [item for item in data.records["detection_latency_summary"]
                if item["scope"] == "trial" and item["performance_group_id"] == group and item["evaluation_type"] == channel]
        for item in rows:
            if not item["decision_coverage"]:
                fig.add_annotation(x=item["trial_id"], y=0, showarrow=False, text=f"{channel} N/A", row=1, col=2,
                                   yshift=14 * index)
        fig.add_trace(go.Bar(
            x=[row["trial_id"] for row in rows],
            y=[float(row["decision_coverage"]) * 100 if row["decision_coverage"] else None for row in rows],
            name="Keputusan IF" if channel == "IF" else "Keputusan operasional",
            customdata=[(row["covered_slots"], row["expected_slots"]) for row in rows],
            marker_color=COLORS[index + 3],
            hovertemplate="%{y:.1f}% (%{customdata[0]}/%{customdata[1]} slot)<extra>%{fullData.name}</extra>",
        ), row=1, col=2)
    fig.update_yaxes(title_text="%", range=[0, 105])
    fig.update_layout(barmode="group")
    return _layout(fig, f"Kualitas data dan cakupan · {_platform_label(trials[0])}", height=495)


def _notification_figures(data: ReportData) -> list[go.Figure]:
    figures = []
    for trial_id in data.trials:
        rows = [row for row in data.telegram_details if row["trial_id"] == trial_id and row["channel"] == "AUTOMATIC"]
        if not rows:
            continue
        fig = make_subplots(rows=3, cols=2, subplot_titles=(
            "Hasil audit dan permintaan API", "Observasi dan dispatch",
            "Waktu respons API", "Distribusi latensi sampai respons API",
            "Latensi perangkat terverifikasi", "Ketidakpastian pengukuran perangkat",
        ), vertical_spacing=0.14)
        attempts = [row for row in rows if row["record_type"] == "ATTEMPT"]
        observations = [row for row in rows if row["record_type"] == "OPPORTUNITY" and row["outcome"] != "NOT_ELIGIBLE"]
        for index, outcome in enumerate(("ELIGIBLE", "SUPPRESSED_COOLDOWN", "SUPPRESSED_DUPLICATE",
                                        "API_ACCEPTED", "API_FAILED", "API_TIMEOUT")):
            matches = [row for row in observations + attempts if row["outcome"] == outcome]
            if matches:
                fig.add_trace(go.Scatter(
                    x=[row["request_start_timestamp_utc"] or row["observation_timestamp_utc"] for row in matches],
                    y=[outcome] * len(matches), mode="markers", marker_color=COLORS[index], name=outcome,
                ), row=1, col=1)
        for key, records, axis, name, color in (
            ("observation_delay_ms", observations, (1, 2), "Observasi", COLORS[0]),
            ("notification_dispatch_delay_ms", attempts, (1, 2), "Dispatch", COLORS[1]),
            ("api_response_time_ms", attempts, (2, 1), "Respons API", COLORS[2]),
            ("verified_end_to_end_ms", attempts, (3, 1), "Penerimaan perangkat", COLORS[3]),
            ("timestamp_uncertainty_ms", attempts, (3, 2), "Ketidakpastian perangkat", COLORS[5]),
        ):
            points = [(row["request_start_timestamp_utc"] or row["observation_timestamp_utc"], value)
                      for row in records if (value := _number(row.get(key))) is not None]
            if points:
                x, y = zip(*points)
                fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker_color=color, name=name), row=axis[0], col=axis[1])
            else:
                fig.add_annotation(text="N/A", x=0.5, y=0.5, xref="x domain", yref="y domain", showarrow=False,
                                   row=axis[0], col=axis[1])
            fig.update_yaxes(title_text="ms", row=axis[0], col=axis[1])
            fig.update_xaxes(title_text="Waktu UTC", row=axis[0], col=axis[1])
        values = [value for row in attempts if (value := _number(row["notification_api_latency_ms"])) is not None]
        fig.add_histogram(x=values, name="Latensi API", marker_color=COLORS[4], row=2, col=2)
        fig.update_xaxes(title_text="ms", row=2, col=2)
        fig.update_yaxes(title_text="Percobaan", row=2, col=2)
        if not values:
            fig.add_annotation(text="N/A", x=0.5, y=0.5, xref="x domain", yref="y domain", showarrow=False, row=2, col=2)
        figures.append(_layout(fig, f"Linimasa Telegram · {escape(trial_id)}", height=920))
    for group in dict.fromkeys(row["group_id"] for row in data.telegram_summary):
        rows = [row for row in data.telegram_summary if row["group_id"] == group and row["channel"] == "AUTOMATIC"
                and row["scope"] in ("scenario", "overall")]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Hasil percobaan API dan supresi", "Cakupan dan tingkat penerimaan"))
        labels = [row["scenario_id"] or "Gabungan" for row in rows]
        for index, (key, name) in enumerate((
            ("api_accepted", "API menerima"), ("api_failed", "API gagal"), ("api_timeout", "API timeout"),
            ("suppressed_cooldown", "Cooldown"), ("suppressed_duplicate", "Duplikat"),
            ("api_acceptance_rate", "Tingkat penerimaan API"), ("valid_timing_coverage", "Cakupan waktu"),
            ("device_receipt_verification_coverage", "Cakupan verifikasi perangkat"),
        )):
            column = 1 if index < 5 else 2
            values = [_number(row[key]) for row in rows]
            fig.add_trace(go.Bar(x=labels, y=[value * (100 if column == 2 else 1) if value is not None else None
                                              for value in values], name=name, marker_color=COLORS[index % len(COLORS)]),
                          row=1, col=column)
        fig.update_yaxes(title_text="Jumlah", row=1, col=1)
        fig.update_yaxes(title_text="%", range=[0, 105], row=1, col=2)
        figures.append(_layout(fig, f"Ringkasan Telegram · {group[:8]}", height=485))
    return figures


def _load_notification_report(data: ReportData, directory: Path) -> None:
    seal = verify_evaluation(directory, "telegram")
    if seal["configuration"] != {"output_schema": telegram.OUTPUT_SCHEMA, "metrics": telegram.METRIC_POLICY}:
        raise ValueError("Incompatible Telegram evaluation configuration")
    if seal["trials"].keys() != data.inputs.keys() or any(
        record.get(key) != data.inputs[trial_id].get(key)
        for trial_id, record in seal["trials"].items()
        for key in ("manifest_sha256", "samples_sha256", "model_sha256", "preprocessing_policy_id")
    ):
        raise ValueError("Telegram evaluation belongs to different trial inputs")
    telegram.verify_notification_inputs([trial.path for trial in data.trials.values()], seal["trials"])
    data.telegram_summary = list(read_csv_rows(directory / "telegram_latency_summary.csv", telegram.SUMMARY_FIELDS))
    data.telegram_details = list(read_csv_rows(directory / "telegram_attempts_and_observations.csv", telegram.RESULT_FIELDS))
    data.telegram_inputs = seal["trials"]
    data.upstream["telegram"] = sha256_file(directory / OUTPUT_PROVENANCE)


def _display(key: str, value: str) -> str:
    if not value:
        return "N/A"
    identifiers = {"trial_id", "scenario_id", "event_id", "source", "model_sha256", "os", "hardware_platform",
                   "group_id", "classification_group_id", "performance_group_id"}
    if key not in identifiers and any(char in value for char in ".eE"):
        try:
            number = Decimal(value)
        except InvalidOperation:
            return value
        if number.is_finite():
            return f"{number:.2f}"
    return value


def _table_data(data: ReportData, names: tuple[str, ...]) -> tuple[tuple[str, ...], list[dict]]:
    schemas = CLASS_FILES | PERF_FILES
    fields = tuple(dict.fromkeys(("tabel_sumber", "catatan_data") + tuple(
        key for name in names for key in schemas[name]
    )))
    rows = [
        {"tabel_sumber": name, "catatan_data": "", **row}
        for name in names for row in data.records[name]
    ]
    return fields, rows


def _markdown(path: Path, title: str, fields: tuple[str, ...], rows: list[dict]) -> None:
    def cell(value: str) -> str:
        return escape(value).replace("|", r"\|").replace("\r", "").replace("\n", "<br>")

    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"# {title}\n\n")
        if not rows:
            stream.write("N/A — data tidak tersedia.\n")
            return
        stream.write("| " + " | ".join(fields) + " |\n")
        stream.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for row in rows:
            stream.write("| " + " | ".join(cell(_display(key, row.get(key, ""))) for key in fields) + " |\n")


def _html_table(fields: tuple[str, ...], rows: list[dict]) -> str:
    if not rows:
        return "<p>N/A — data tidak tersedia.</p>"
    header = "".join(f"<th scope='col'>{escape(key)}</th>" for key in fields)
    body = "".join("<tr>" + "".join(
        f"<td>{escape(_display(key, row.get(key, '')))}</td>" for key in fields
    ) + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def _static_variants(figure: go.Figure, label: str):
    if not figure.layout.updatemenus:
        yield label, "", figure
        return
    buttons = figure.layout.updatemenus[0].buttons
    for index, (trace, button) in enumerate(zip(figure.data, buttons), 1):
        variant = go.Figure(data=[trace], layout=figure.layout)
        variant.data[0].visible = True
        variant.layout.updatemenus = ()
        variant.layout.annotations = ()
        variant.update_layout(title_text=f"{figure.layout.title.text}<br><sup>{button.label}</sup>")
        yield f"{label}-matriks-{index:03d}", button.label, variant


def _export_figures(
    output: Path, figure: go.Figure, label: str, formats: tuple[str, ...], disabled: set[str], warnings: list[str],
) -> list[str]:
    links = []
    for name, caption, variant in _static_variants(figure, label):
        for extension in formats:
            if extension in disabled:
                continue
            filename = f"{name}.{extension}"
            try:
                image = variant.to_image(format=extension, width=EXPORT_WIDTH, height=variant.layout.height,
                                         scale=PNG_SCALE if extension == "png" else 1)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                disabled.add(extension)
                warnings.append(f"Ekspor {extension.upper()} berhenti pada {name}. {str(exc).strip()}")
            else:
                (output / "figures" / filename).write_bytes(image)
                title = f"{extension.upper()} · {escape(caption)}" if caption else extension.upper()
                links.append(f"<a href='figures/{filename}'>{title}</a>")
    return links


def _figure_gallery(output: Path, figures, static_formats: tuple[str, ...]) -> tuple[list[str], list[str]]:
    warnings, section = [], []
    disabled = set()
    if static_formats:
        (output / "figures").mkdir()
    for number, figure in enumerate(figures, 1):
        label = f"grafik-{number:03d}"
        links = _export_figures(output, figure, label, static_formats, disabled, warnings) if static_formats else []
        section.append("<figure>" + figure.to_html(
            full_html=False, include_plotlyjs=False, div_id=label,
            config={"responsive": True, "toImageButtonOptions": {"width": EXPORT_WIDTH, "scale": PNG_SCALE}},
        ) + ("<figcaption>Unduh " + " · ".join(links) + "</figcaption>" if links else "") + "</figure>")
    return section, warnings


def _visualization_config(gap_seconds: float, static_formats: tuple[str, ...]) -> dict:
    return {
        "gap_threshold_seconds": _gap_threshold(gap_seconds), "gap_comparison": ">",
        "time_basis": "recorded UTC timestamps", "static_formats": list(dict.fromkeys(static_formats)),
        "png_width_px": EXPORT_WIDTH * PNG_SCALE, "svg_width_px": EXPORT_WIDTH,
    }


def _write_report(
    output: Path, data: ReportData, static_formats: tuple[str, ...],
) -> None:
    tables_path = output / "tables"
    tables_path.mkdir()
    table_data = {}
    for filename, title, inputs in TABLES:
        fields, rows = _table_data(data, inputs)
        name = f"table_{filename}"
        classification.write_evaluation_csv(tables_path / f"{name}.csv", fields, rows)
        _markdown(tables_path / f"{name}.md", title, fields, rows)
        table_data[filename] = fields, rows
    (output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    section = ["<section><h2>SENSOR</h2>"]
    if any(record["provenance_status"] == "LEGACY_UNVERIFIED" for record in data.inputs.values()):
        section.append("<p>Hasil dari trial LEGACY_UNVERIFIED bersifat eksploratif. "
                       "Kolom classification_valid menunjukkan validitas metrik pada setiap kanal.</p>")
    section.append("<h3>Identitas eksperimen dan konfigurasi</h3>")
    for trial in data.trials.values():
        timeline = PlotTimeline.from_rows(trial.rows, data.gap_seconds)
        metadata = {
            **trial.manifest, "classification_group_id": trial.classification_group,
            "performance_group_id": trial.performance_group,
            "Phase 4": trial.classification_status.get("exclusion_reason") or "Disertakan",
            "Provenance": data.inputs.get(trial.identity, {}).get("provenance_status", ""),
            "Phase 5": trial.performance_status.get("exclusion_reason") or "Disertakan",
            "validasi_event": trial.performance_status.get("event_status"),
            "catatan_event": trial.performance_status.get("event_error"),
            "audit_celah_akuisisi": timeline.audit(),
        }
        pretty = escape(json.dumps(metadata, ensure_ascii=False, indent=2))
        section.append(f"<details><summary>{trial.identity} · {effective_scenario(trial.manifest)}</summary><pre>{pretty}</pre></details>")
    section.append("<h3>Grafik klasifikasi, temporal, komputasi, dan sampling</h3>")
    figures, warnings = _figure_gallery(output, [*build_figures(data), *_notification_figures(data)], static_formats)
    section.extend(figures)
    section.append("<h3>Tabel penelitian</h3>")
    for filename, title, _ in TABLES:
        fields, rows = table_data[filename]
        table = _html_table(fields, rows)
        section.append(f"<details><summary>{title}</summary><p><a href='tables/table_{filename}.csv'>CSV</a> · "
                       f"<a href='tables/table_{filename}.md'>Markdown</a></p>{table}</details>")
    if data.telegram_summary:
        supplement = output / "telegram"
        supplement.mkdir()
        classification.write_evaluation_csv(supplement / "functional_latency.csv", telegram.SUMMARY_FIELDS, data.telegram_summary)
        _markdown(supplement / "functional_latency.md", "Uji fungsional dan latensi Telegram",
                  telegram.SUMMARY_FIELDS, data.telegram_summary)
        section.append("<h3>Lampiran Telegram</h3><p>Penerimaan API dan penerimaan perangkat dipisahkan. "
                       "<a href='telegram/functional_latency.csv'>CSV</a> · "
                       "<a href='telegram/functional_latency.md'>Markdown</a></p>"
                       + _html_table(telegram.SUMMARY_FIELDS, data.telegram_summary))
    else:
        section.append("<h3>Lampiran Telegram</h3><p>N/A · Evaluasi audit Telegram tidak tersedia.</p>")
    section.append("</section>")
    limitations = [
        "Metrik yang tidak terdefinisi ditampilkan sebagai N/A. Grafik durasi hanya menempatkan nilai yang tersedia pada sumbu numerik.",
        f"Garis linimasa terputus pada jeda pengukuran di atas {data.gap_seconds:g} detik dan pada nilai yang hilang.",
        "Skor IF menggunakan decision_function. Area merah menunjukkan skor di bawah nol. "
        "Pita jingga menandai interval anomali dari ledger independen.",
        "Sampling fisik hanya ditampilkan untuk SENSOR. Observed overrun menunjukkan interval yang melampaui target.",
        "Deadline miss memakai waktu selesai setelah flush CSV dan jadwal rilis asli. "
        "Slot dilewati, keterlambatan jadwal, komputasi pipeline, dan latensi deteksi memiliki metrik terpisah.",
        "Atribusi keputusan SENSOR bergantung pada kualitas sinkronisasi waktu referensi dan akuisisi.",
        "Provenance mencatat hash input trial, ledger, evaluator, dan keluaran laporan.",
    ] + warnings
    rendered_limits = "".join(f"<li>{escape(item)}</li>" for item in limitations)
    styles = """
    body{background:#fff;color:#172536;font:16px/1.55 Arial,sans-serif;margin:0}
    main{max-width:1480px;margin:auto;padding:2rem clamp(1rem,4vw,3rem)}
    h1,h2,h3{line-height:1.2} section{border-top:1px solid #c9d4dc;margin-top:2rem;padding-top:1rem}
    .scroll{overflow:auto} table{border-collapse:collapse;font-size:.9rem}
    th,td{padding:.4rem .65rem;text-align:left;border-bottom:1px solid #d9e2e9;white-space:nowrap}
    th{background:#f2f6f8} summary{cursor:pointer;font-weight:bold}
    details,figure{margin:.8rem 0;padding:.5rem 0} pre{overflow:auto}
    a{color:#085886} figcaption{font-size:.9rem}
    """
    document = (
        "<!doctype html><html lang='id'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Laporan Pengujian BAB 6</title><style>{styles}</style>"
        "<script src='plotly.min.js'></script></head><body><main>"
        "<h1>Laporan Pengujian BAB 6</h1>"
        "<p>S1 kondisi normal · S2 kenaikan bertahap · S3 kenaikan mendadak yang bertahan</p>"
        + "\n".join(section) + f"<section><h2>Keterbatasan hasil</h2><ul>{rendered_limits}</ul></section>"
        "</main></body></html>"
    )
    (output / "report.html").write_text(document, encoding="utf-8")
    for warning in warnings:
        print(warning)


def generate_report(
    trial_dirs: list[Path], classification_dir: Path, performance_dir: Path, output_dir: Path,
    *, static_formats: tuple[str, ...] = (), gap_seconds: float = DEFAULT_GAP_SECONDS, telegram_dir: Path | None = None,
) -> Path:
    if any(extension not in ("png", "svg") for extension in static_formats):
        raise ValueError("Format ekspor statis harus png atau svg")
    visualization = _visualization_config(gap_seconds, static_formats)
    data = load_report_data(trial_dirs, classification_dir, performance_dir)
    data.gap_seconds = gap_seconds
    if telegram_dir is not None:
        _load_notification_report(data, telegram_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_report(output_dir, data, tuple(dict.fromkeys(static_formats)))
    classification.verify_evaluation_inputs(trial_dirs, data.inputs, data.label_revision)
    for kind, folder in (("classification", classification_dir), ("performance", performance_dir)):
        verify_evaluation(folder, kind)
        if sha256_file(folder / OUTPUT_PROVENANCE) != data.upstream[kind]:
            raise ValueError(f"{kind} provenance changed during report generation")
    if telegram_dir is not None:
        verify_evaluation(telegram_dir, "telegram")
        telegram.verify_notification_inputs(trial_dirs, data.telegram_inputs)
        if sha256_file(telegram_dir / OUTPUT_PROVENANCE) != data.upstream["telegram"]:
            raise ValueError("Telegram provenance changed during report generation")
    seal_evaluation(output_dir, "report", {
        "label_revision": data.label_revision, "static_formats": list(dict.fromkeys(static_formats)),
        "performance_schema_version": performance.PERFORMANCE_SCHEMA_VERSION,
        "event_eligibility": performance.EVENT_ELIGIBILITY,
        "cycle_timing": performance.TIMING_POLICY,
        "telegram_metrics": telegram.METRIC_POLICY if data.telegram_inputs else None,
        "visualization": {**visualization, "if_score_boundary": 0},
        "acquisition_gaps": {
            trial.identity: PlotTimeline.from_rows(trial.rows, gap_seconds).audit()
            for trial in data.trials.values() if trial.performance_status["included"]
        },
    }, data.inputs, **data.upstream)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dirs", nargs="+", type=Path)
    parser.add_argument("--classification-dir", type=Path, required=True)
    parser.add_argument("--performance-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--static", choices=("png", "svg"), action="append", default=[])
    parser.add_argument("--gap-seconds", type=float, default=DEFAULT_GAP_SECONDS)
    parser.add_argument("--telegram-dir", type=Path)
    args = parser.parse_args()
    try:
        output = generate_report(args.trial_dirs, args.classification_dir, args.performance_dir, args.output_dir,
                                 static_formats=tuple(args.static), gap_seconds=args.gap_seconds, telegram_dir=args.telegram_dir)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(output / "report.html")


if __name__ == "__main__":
    main()
