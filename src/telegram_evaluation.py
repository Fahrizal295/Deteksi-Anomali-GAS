"""Evaluate sealed Telegram notification audits and independent device receipts."""

from __future__ import annotations
from .scenario_correction import effective_scenario

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .experiment_logging import verify_trial_integrity
from .ground_truth import read_trial_manifest
from .offline_evaluation import compatibility_group, write_evaluation_csv
from .performance_evaluation import STAT_FIELDS, _stats
from .provenance import seal_evaluation, sha256_file
from .telegram_audit import AUDIT_FIELDS, DURATIONS, verified_notifications, verified_receipts

OUTPUT_SCHEMA = "1.0"
RESULT_FIELDS = AUDIT_FIELDS + ("evaluation_trial_id", "timestamp_uncertainty_ms", "verified_end_to_end_ms")
SUMMARY_FIELDS = (
    "scope", "group_id", "trial_id", "scenario_id", "channel", "model_sha256", "preprocessing_policy_id",
    "audit_status", "notification_opportunities", "eligible_notifications", "suppressed_notifications",
    "suppressed_cooldown", "suppressed_duplicate", "not_eligible", "unresolved_observations",
    "api_attempts", "api_accepted", "api_failed", "api_timeout", "unique_notification_count", "unique_accepted_count",
    "api_acceptance_rate", "api_response_timing_coverage", "valid_timing_coverage",
    "accepted_dispatches", "verified_device_receipts", "device_receipt_verification_coverage",
) + tuple(f"{duration}_{stat}" for duration in DURATIONS for stat in STAT_FIELDS)
METRIC_POLICY = {
    "opportunities": "correlated automatic transition candidates (eligible plus cooldown); repeated polls counted separately",
    "automatic_attribution": "only automatic rows correlated to a sealed SENSOR sample",
    "command_attribution": "authorized and rejected operations in the trial audit window; no sensor attribution",
    "api_acceptance_rate": "API_ACCEPTED / all API attempts, including failures and timeouts",
    "unique_notification_count": "distinct notification IDs with at least one API attempt",
    "valid_timing_coverage": "attempts with valid decision-to-API-response timing / API attempts",
    "api_response_timing_coverage": "attempts with a measured monotonic API response time / API attempts",
    "device_receipt_verification_coverage": "matched independently verified device receipts / accepted automatic dispatches",
    "observation_delay_ms": "first observation minus decision; eligible and cooldown opportunities",
    "notification_dispatch_delay_ms": "attempt start minus decision; synchronized UTC",
    "notification_api_latency_ms": "HTTP/API response timestamp minus decision; synchronized UTC",
    "api_response_time_ms": "elapsed same-process monotonic time through response body or an HTTP error status",
    "verified_end_to_end_ms": "independent device receipt minus original decision; synchronized UTC and explicit evidence",
}


def notification_inputs(trial: Path) -> tuple[dict, dict, list[dict]]:
    manifest = read_trial_manifest(trial)
    if manifest.get("trial_status") == "COMPLETED":
        verify_trial_integrity(trial, manifest)
    notification, rows = verified_notifications(trial)
    receipt, receipts = verified_receipts(trial, notification, rows)
    samples = trial / "samples.csv"
    record = {
        **notification, **receipt, "manifest_sha256": sha256_file(trial / "manifest.json"),
        "samples_sha256": sha256_file(samples) if samples.is_file() else None,
        "model_sha256": manifest.get("model_sha256"), "preprocessing_policy_id": manifest.get("preprocessing_policy_id"),
    }
    for row in rows:
        identity = tuple(row[key] for key in ("notification_id", "dispatch_id", "telegram_message_id"))
        if row["outcome"] == "API_ACCEPTED" and identity in receipts:
            row.update(receipts[identity], device_receipt_status="DEVICE_RECEIPT_VERIFIED")
    return manifest, record, rows


def _ratio(a, b):
    return a / b if b else None


def _summary(identity: dict, rows: list[dict], channel: str, available: int, trials: int) -> dict:
    observed = [row for row in rows if row["channel"] == channel]
    attributable = observed if channel == "COMMAND" else [row for row in observed if row["correlation_status"] == "CORRELATED"]
    opportunities = [row for row in attributable if row["record_type"] == "OPPORTUNITY"]
    attempts = [row for row in attributable if row["record_type"] == "ATTEMPT"]
    observed_attempts = Counter(row["outcome"] for row in attempts)
    outcomes = Counter(row["outcome"] for row in opportunities)
    eligible = outcomes["ELIGIBLE"]
    cooled = outcomes["SUPPRESSED_COOLDOWN"]
    duplicate = outcomes["SUPPRESSED_DUPLICATE"]
    accepted = [row for row in attempts if row["outcome"] == "API_ACCEPTED"]
    accepted_dispatches = len({row["dispatch_id"] for row in accepted})
    receipts = sum(row["device_receipt_status"] == "DEVICE_RECEIPT_VERIFIED" for row in accepted)
    result = {
        **identity, "channel": channel,
        "audit_status": "VERIFIED" if available == trials else "PARTIAL" if available else "UNAVAILABLE",
        "notification_opportunities": eligible + cooled, "eligible_notifications": eligible,
        "suppressed_notifications": cooled + duplicate, "suppressed_cooldown": cooled, "suppressed_duplicate": duplicate,
        "not_eligible": outcomes["NOT_ELIGIBLE"], "unresolved_observations": (
            sum(row["record_type"] == "OPPORTUNITY" for row in observed) - len(opportunities) if channel == "AUTOMATIC" else 0
        ),
        "api_attempts": len(attempts), "api_accepted": len(accepted), "api_failed": observed_attempts["API_FAILED"],
        "api_timeout": observed_attempts["API_TIMEOUT"], "unique_notification_count": len({row["notification_id"] for row in attempts}),
        "unique_accepted_count": len({row["notification_id"] for row in accepted}),
        "api_acceptance_rate": _ratio(len(accepted), len(attempts)),
        "api_response_timing_coverage": _ratio(sum(bool(row.get("api_response_time_ms")) for row in attempts), len(attempts)),
        "valid_timing_coverage": _ratio(sum(bool(row.get("notification_api_latency_ms")) for row in attempts), len(attempts)),
        "accepted_dispatches": accepted_dispatches, "verified_device_receipts": receipts,
        "device_receipt_verification_coverage": _ratio(receipts, accepted_dispatches) if channel == "AUTOMATIC" else None,
    }
    transitions = [row for row in opportunities if row["outcome"] in ("ELIGIBLE", "SUPPRESSED_COOLDOWN")]
    for key in DURATIONS:
        candidates = transitions if key == "observation_delay_ms" else attempts
        values = [float(row[key]) for row in candidates if row.get(key) not in ("", None)]
        result.update({f"{key}_{stat}": value for stat, value in _stats(values).items()})
    if not available:
        result.update(dict.fromkeys(key for key in SUMMARY_FIELDS if key not in identity and key not in ("channel", "audit_status")))
    return result


def verify_notification_inputs(trials: list[Path], expected: dict) -> None:
    current = {}
    for trial in trials:
        manifest, record, _ = notification_inputs(trial)
        if manifest["trial_id"] in current:
            raise ValueError("Duplicate Telegram evaluation trial")
        current[manifest["trial_id"]] = record
    if current != expected:
        raise ValueError("Notification inputs or receipt provenance changed")


def evaluate_notifications(trials: list[Path], output: Path) -> Path:
    if not trials:
        raise ValueError("Provide at least one notification evaluation trial")
    inputs, details, groups = {}, [], defaultdict(list)
    seen = set()
    for trial in trials:
        manifest, record, rows = notification_inputs(trial)
        trial_id, scenario_id = manifest["trial_id"], effective_scenario(manifest)
        if trial_id.casefold() in seen:
            raise ValueError("Duplicate Telegram evaluation trial")
        seen.add(trial_id.casefold())
        inputs[trial_id] = record
        details.extend({**row, "evaluation_trial_id": trial_id} for row in rows)
        group, _ = compatibility_group(manifest)
        for scope, keys in (("trial", (trial_id, scenario_id)), ("scenario", (None, scenario_id)), ("overall", (None, None))):
            groups[(scope, group, *keys)].append((record, rows))
    summaries = []
    for (scope, group, trial_id, scenario_id), entries in groups.items():
        record = entries[0][0]
        identity = {
            "scope": scope, "group_id": group, "trial_id": trial_id, "scenario_id": scenario_id,
            "model_sha256": record["model_sha256"], "preprocessing_policy_id": record["preprocessing_policy_id"],
        }
        available = sum(item["status"] == "VERIFIED" for item, _ in entries)
        for channel in ("AUTOMATIC", "COMMAND"):
            summaries.append(_summary(identity, [row for _, rows in entries for row in rows], channel, available, len(entries)))
    output.mkdir(parents=True, exist_ok=False)
    write_evaluation_csv(output / "telegram_latency_summary.csv", SUMMARY_FIELDS, summaries)
    write_evaluation_csv(output / "telegram_attempts_and_observations.csv", RESULT_FIELDS, details)
    verify_notification_inputs(trials, inputs)
    seal_evaluation(output, "telegram", {"output_schema": OUTPUT_SCHEMA, "metrics": METRIC_POLICY}, inputs)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(evaluate_notifications(args.trials, args.output_dir))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
