"""Evaluate stored BAB 6 classifications without running the model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .evaluation import binary_confusion_counts
from .experiment_logging import EXPERIMENT_FIELDS, EXPERIMENT_DATASET_SCHEMA_VERSION, SEALED_EXPERIMENT_SCHEMAS
from .ground_truth import (
    LABEL_FIELDS,
    SENSOR_LABELS,
    evaluation_input,
    if_exclusion_reasons,
    label_paths,
    match_sample_intervals,
    parse_boolean,
    read_csv_rows,
    read_trial_manifest,
)
from .preprocessing import CO_FRAME_POLICY_ID
from .provenance import seal_evaluation
from .warning_manager import WarningStatus
from .scenario_correction import effective_scenario

EVALUATION_TYPES = ("IF", "OPERATIONAL")
CONFIG_FIELDS = (
    "experiment_schema_version", "model_type", "model_status", "model_feature_names",
    "isolation_forest_config", "sampling_interval_seconds", "moving_average_window",
    "co_threshold_ppm", "co2_threshold_ppm",
    "preprocessing_policy_id", "co_max_frame_age_seconds", "sensor_configuration", "dataset_role",
)
METRIC_DEFINITIONS = {
    "accuracy": "(TP + TN) / (TP + TN + FP + FN)",
    "precision": "TP / (TP + FP)",
    "recall": "TP / (TP + FN)",
    "f1_score": "2 * TP / (2 * TP + FP + FN)",
    "false_alarm_rate": "FP / (FP + TN)",
    "specificity": "TN / (TN + FP)",
    "evaluation_coverage": "eligible_samples / total_samples",
}
COUNT_FIELDS = ("tn", "fp", "fn", "tp")
IDENTITY_FIELDS = (
    "scope", "group_id", "source", "model_sha256", "configuration_json", "trial_id",
    "scenario_id", "evaluation_type", "trial_count",
)
CONFUSION_FIELDS = IDENTITY_FIELDS + ("eligible_samples", "classification_valid") + COUNT_FIELDS
METRIC_FIELDS = IDENTITY_FIELDS + (
    "total_samples", "eligible_samples", "excluded_samples", "evaluation_coverage",
    "classification_valid",
) + COUNT_FIELDS + tuple(
    key for metric in METRIC_DEFINITIONS if metric != "evaluation_coverage"
    for key in (metric, f"{metric}_denominator")
)
QUALITY_FIELDS = IDENTITY_FIELDS + (
    "trial_status", "included", "trial_exclusion_reason", "manifest_sample_count", "total_samples", "eligible_samples",
    "excluded_samples", "evaluation_coverage", "exclusion_reasons", "eligibility_flag_mismatches",
    "co_unique_frames", "co_frame_reuse",
)
OPERATIONAL_PREDICTIONS = {
    WarningStatus.NORMAL.value: False,
    WarningStatus.EARLY_WARNING.value: True,
    WarningStatus.THRESHOLD_ALERT.value: True,
}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class Counts:
    tn: int
    fp: int
    fn: int
    tp: int

    @classmethod
    def from_predictions(cls, actual: list[bool], predicted: list[bool]) -> Counts:
        if not actual and not predicted:
            return cls(0, 0, 0, 0)
        return cls(*binary_confusion_counts(actual, predicted))

    def items(self) -> tuple[int, int, int, int]:
        return self.tn, self.fp, self.fn, self.tp

    def metrics(self, total: int) -> dict:
        tn, fp, fn, tp = self.items()
        eligible = tn + fp + fn + tp
        result = dict(zip(COUNT_FIELDS, self.items()))
        result.update(
            total_samples=total, eligible_samples=eligible, excluded_samples=total - eligible,
            evaluation_coverage=_ratio(eligible, total),
        )
        scores = {
            "accuracy": (tp + tn, eligible),
            "precision": (tp, tp + fp),
            "recall": (tp, tp + fn),
            "f1_score": (2 * tp, 2 * tp + fp + fn),
            "false_alarm_rate": (fp, fp + tn),
            "specificity": (tn, tn + fp),
        }
        for metric, (numerator, denominator) in scores.items():
            result[metric] = _ratio(numerator, denominator)
            result[f"{metric}_denominator"] = denominator
        return result


@dataclass
class Channel:
    actual: list[bool] = field(default_factory=list)
    predicted: list[bool] = field(default_factory=list)
    reasons: Counter[str] = field(default_factory=Counter)

    def observe(self, label: int | None, positive: bool, reasons: list[str]) -> None:
        if reasons:
            self.reasons.update(reasons)
        else:
            self.actual.append(label == 1)
            self.predicted.append(positive)


@dataclass
class Trial:
    manifest: dict
    group_id: str
    configuration: dict
    total: int
    counts: dict[str, Counts]
    quality: list[dict]
    excluded_reason: str | None = None

    def identity(self, channel: str) -> dict:
        return {
            "scope": "trial", "group_id": self.group_id, "source": self.manifest["source"],
            "model_sha256": self.manifest.get("model_sha256"), "configuration_json": _json(self.configuration),
            "trial_id": self.manifest["trial_id"], "scenario_id": effective_scenario(self.manifest),
            "evaluation_type": channel, "trial_count": 1,
        }


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def compatibility_group(manifest: dict) -> tuple[str, dict]:
    config = {key: manifest.get(key) for key in CONFIG_FIELDS}
    model_hash = manifest.get("model_sha256")
    if model_hash is not None and (
        not isinstance(model_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", model_hash)
    ):
        raise ValueError("manifest model_sha256 must be null or a lowercase SHA-256 digest")
    if manifest.get("experiment_schema_version") in SEALED_EXPERIMENT_SCHEMAS:
        if (manifest.get("preprocessing_policy_id"), manifest.get("dataset_schema_version")) != (
            CO_FRAME_POLICY_ID, EXPERIMENT_DATASET_SCHEMA_VERSION,
        ):
            raise ValueError("Incompatible preprocessing policy or experiment dataset schema")
        expected = {
            "co_frame_policy_id": CO_FRAME_POLICY_ID,
            "co_max_frame_age_seconds": manifest.get("co_max_frame_age_seconds"),
            "moving_average_window": manifest.get("moving_average_window"),
            "sampling_interval_seconds": manifest.get("sampling_interval_seconds"),
        }
        if manifest.get("model_status") == "READY" and (
            model_hash is None or manifest.get("model_preprocessing") != expected
        ):
            raise ValueError("Incompatible model preprocessing provenance")
    key = {"source": manifest["source"], "model_sha256": model_hash, "configuration": config}
    if model_hash is None:
        key["unverified_model_trial"] = manifest["trial_id"]
    return hashlib.sha256(_json(key).encode("utf-8")).hexdigest(), config


def stored_ground_truth(row: dict) -> int | None:
    value = row["ground_truth"]
    if value not in ("", "0", "1"):
        raise ValueError("ground_truth must be empty, 0, or 1")
    label = int(value) if value else None
    source = row["label_source"]
    if source:
        if source not in SENSOR_LABELS or SENSOR_LABELS[source] != label or not row["event_id"].strip():
            raise ValueError("Stored ground truth does not have matching independent label provenance")
    elif label is not None or row["event_id"]:
        raise ValueError("Stored ground truth is missing independent label provenance")
    return label


def validate_event_label(row: dict, label: int | None, event) -> None:
    stored = (label, row["event_id"], row["label_source"])
    expected = (event.label, event.event_id, event.source) if event else (None, "", "")
    if stored != expected:
        raise ValueError(f"Stored ground truth disagrees with trial_events.csv at sample {row['sample_index']}")


def _operational_reasons(valid: bool, label: int | None, status: str) -> list[str]:
    reasons = []
    if not valid:
        reasons.append("INVALID_SAMPLE")
    if label is None:
        reasons.append("AMBIGUOUS_OR_UNLABELED")
    if status == WarningStatus.SENSOR_ERROR.value:
        reasons.append("SENSOR_ERROR")
    elif status not in OPERATIONAL_PREDICTIONS:
        reasons.append("INVALID_OPERATIONAL_STATUS")
    return reasons


def _exclude_trial(trial: Trial, reason: str, observed: int | None = None) -> Trial:
    trial.excluded_reason = reason
    for channel in EVALUATION_TYPES:
        trial.quality.append({
            **trial.identity(channel), "trial_status": trial.manifest.get("trial_status"),
            "included": False, "trial_exclusion_reason": reason,
            "manifest_sample_count": trial.manifest.get("sample_count"), "total_samples": observed,
        })
    return trial


def trial_input_issue(trial_dir: Path, manifest: dict, *, require_raw: bool = False, revision: int = 1) -> str | None:
    total = manifest.get("sample_count")
    if total is not None and (type(total) is not int or total < 0):
        raise ValueError("Manifest sample_count must be a nonnegative integer")
    status = manifest.get("trial_status")
    if status != "COMPLETED":
        return f"TRIAL_{status or 'UNKNOWN'}"
    if not label_paths(trial_dir, revision)[1].is_file():
        return "MISSING_LABELED_SAMPLES"
    if require_raw and not (trial_dir / "samples.csv").is_file():
        return "MISSING_SAMPLES"
    if not manifest.get("end_timestamp_utc") or total is None:
        return "INCOMPLETE_MANIFEST"
    return None


def _read_trial(trial_dir: Path, manifest: dict, revision: int = 1) -> Trial:
    group_id, configuration = compatibility_group(manifest)
    issue = trial_input_issue(trial_dir, manifest, revision=revision)
    total = manifest.get("sample_count")
    trial = Trial(manifest, group_id, configuration, total or 0, {}, [])
    if issue is not None:
        return _exclude_trial(trial, issue)

    channels = {name: Channel() for name in EVALUATION_TYPES}
    events_path, labeled, _ = label_paths(trial_dir, revision)
    verify_events = events_path.is_file()
    rows = read_csv_rows(labeled, EXPERIMENT_FIELDS + LABEL_FIELDS)
    frame_ids = set()
    reused = mismatches = observed = 0
    for row, event in match_sample_intervals(rows, trial_dir, manifest, verify_events=verify_events, revision=revision):
        observed += 1
        label = stored_ground_truth(row)
        if verify_events:
            validate_event_label(row, label, event)
        valid = parse_boolean(row["valid"], "valid")
        parse_boolean(row["feature_ready"], "feature_ready")
        flag = parse_boolean(row["evaluation_eligible"], "evaluation_eligible")
        reasons = if_exclusion_reasons(row, manifest, label, check_prediction=True)
        if flag != (not reasons):
            mismatches += 1
        if not flag and not reasons:
            reasons.append("FLAGGED_INELIGIBLE")
        channels["IF"].observe(label, row["if_prediction"] == "-1", reasons)

        warning = row["safety_status"]
        channels["OPERATIONAL"].observe(
            label, OPERATIONAL_PREDICTIONS.get(warning, False), _operational_reasons(valid, label, warning)
        )
        if row["co_frame_id"]:
            if not re.fullmatch(r"[0-9]+", row["co_frame_id"]):
                raise ValueError("co_frame_id must be empty or a nonnegative integer")
            frame_ids.add(int(row["co_frame_id"]))
        reused += row["co_frame_state"] == "REUSED"
    if observed != total:
        return _exclude_trial(trial, "LABELED_SAMPLE_COUNT_MISMATCH", observed)

    for name, channel in channels.items():
        trial.counts[name] = counts = Counts.from_predictions(channel.actual, channel.predicted)
        quality = counts.metrics(observed)
        trial.quality.append({
            **trial.identity(name), "trial_status": manifest["trial_status"], "included": True, "manifest_sample_count": total,
            **{key: quality[key] for key in ("total_samples", "eligible_samples", "excluded_samples", "evaluation_coverage")},
            "exclusion_reasons": _json(channel.reasons),
            "eligibility_flag_mismatches": mismatches if name == "IF" else None,
            "co_unique_frames": len(frame_ids) if manifest["source"] == "SENSOR" else None,
            "co_frame_reuse": reused if manifest["source"] == "SENSOR" else None,
        })
    return trial


def _metrics_for_trials(trials: list[Trial], scope: str) -> list[dict]:
    groups = defaultdict(list)
    for trial in trials:
        if trial.excluded_reason is None:
            keys = {
                "trial": (trial.manifest["trial_id"],),
                "scenario": (trial.group_id, effective_scenario(trial.manifest)),
                "overall": (trial.group_id,),
            }
            groups[keys[scope]].append(trial)
    records = []
    for _, members in sorted(groups.items()):
        for channel in EVALUATION_TYPES:
            identity = members[0].identity(channel)
            identity.update(scope=scope, trial_count=len(members))
            if scope != "trial":
                identity["trial_id"] = None
            if scope == "overall":
                identity["scenario_id"] = None
            counts = Counts(*(sum(items) for items in zip(*(member.counts[channel].items() for member in members))))
            metrics = counts.metrics(sum(member.total for member in members))
            records.append({**identity, **metrics, "classification_valid": (
                members[0].manifest["experiment_schema_version"] in SEALED_EXPERIMENT_SCHEMAS
                and metrics["eligible_samples"] > 0
            )})
    return records


def write_evaluation_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify_evaluation_inputs(trial_dirs: list[Path], inputs: dict, revision: int) -> None:
    current = {}
    seen = set()
    for path in trial_dirs:
        manifest = read_trial_manifest(path)
        if manifest["trial_id"].casefold() in seen:
            raise ValueError(f"Duplicate trial_id: {manifest['trial_id']}")
        seen.add(manifest["trial_id"].casefold())
        current[manifest["trial_id"]] = evaluation_input(path, manifest, revision)
    if current != inputs:
        raise ValueError("Trial input SHA-256 or identity changed during evaluation")


def evaluate_trials(trial_dirs: list[Path], output_dir: Path, *, label_revision: int = 1) -> Path:
    if not trial_dirs:
        raise ValueError("Provide at least one trial directory")
    trials = []
    seen = set()
    inputs = {}
    for trial_dir in trial_dirs:
        try:
            manifest = read_trial_manifest(trial_dir)
            trial_id = manifest["trial_id"]
            if trial_id.casefold() in seen:
                raise ValueError(f"Duplicate trial_id: {trial_id}")
            seen.add(trial_id.casefold())
            inputs[trial_id] = evaluation_input(trial_dir, manifest, label_revision)
            trials.append(_read_trial(trial_dir, manifest, label_revision))
        except (OSError, ValueError, csv.Error) as exc:
            raise ValueError(f"{trial_dir}: {exc}") from exc

    per_trial = _metrics_for_trials(trials, "trial")
    per_scenario = _metrics_for_trials(trials, "scenario")
    overall = _metrics_for_trials(trials, "overall")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_evaluation_csv(output_dir / "metrics_per_trial.csv", METRIC_FIELDS, per_trial)
    write_evaluation_csv(output_dir / "metrics_per_scenario.csv", METRIC_FIELDS, per_scenario)
    write_evaluation_csv(output_dir / "metrics_overall.csv", METRIC_FIELDS, overall)
    write_evaluation_csv(
        output_dir / "confusion_matrix.csv", CONFUSION_FIELDS,
        per_trial + per_scenario + overall,
    )
    write_evaluation_csv(output_dir / "data_quality.csv", QUALITY_FIELDS, [row for trial in trials for row in trial.quality])
    summary = {
        "evaluation_schema_version": "1.0",
        "positive_class": "anomaly",
        "confusion_matrix_order": [["TN", "FP"], ["FN", "TP"]],
        "metric_definitions": METRIC_DEFINITIONS,
        "undefined_metrics": "null when the denominator is zero",
        "grouping": "source, SHA-256, and configuration; unavailable hashes are isolated per trial",
        "event_validation": "verified independent ledger for current trials; legacy results are exploratory",
        "eligibility": {
            "IF": "stored flag, valid sample, ready features, independent label, original ready IF, native class",
            "OPERATIONAL": "valid sample, independent label, recognized NORMAL/EARLY WARNING/THRESHOLD ALERT",
        },
        "trial_count": len(trials),
        "included_trials": sum(trial.excluded_reason is None for trial in trials),
        "trials": [{
            "input_directory": str(path),
            "manifest": trial.manifest,
            "group_id": trial.group_id,
            "included": trial.excluded_reason is None,
            "exclusion_reason": trial.excluded_reason,
            "input_provenance": inputs[trial.manifest["trial_id"]],
        } for path, trial in zip(trial_dirs, trials)],
        "overall_percentages": [{
            **{key: row[key] for key in ("group_id", "source", "model_sha256", "evaluation_type",
                                         "trial_count", "total_samples", "eligible_samples", "classification_valid")},
            **{metric: None if row[metric] is None else round(row[metric] * 100, 6)
               for metric in METRIC_DEFINITIONS},
        } for row in overall],
    }
    with (output_dir / "evaluation_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    verify_evaluation_inputs(trial_dirs, inputs, label_revision)
    seal_evaluation(output_dir, "classification", {
        "label_revision": label_revision,
        "groups": {trial.group_id: trial.configuration for trial in trials},
        "metric_definitions": METRIC_DEFINITIONS,
    }, inputs)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for evaluation outputs")
    parser.add_argument("--label-revision", type=int, default=1)
    args = parser.parse_args()
    try:
        output = evaluate_trials(args.trial_dirs, args.output_dir, label_revision=args.label_revision)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(output)


if __name__ == "__main__":
    main()
