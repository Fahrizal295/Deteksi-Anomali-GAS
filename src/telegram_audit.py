"""Append-only Telegram audit and explicit finalization of a closed trial writer."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from uuid import uuid4

from .acquisition_control import AcquisitionLock
from .experiment_logging import EXPERIMENT_FIELDS, verify_trial_integrity
from .ground_truth import read_csv_rows, read_trial_manifest
from .provenance import explicit_utc, read_json, sha256_file, utc_now, verify_sha256, write_new_json

AUDIT_DIR = "telegram_audit"
AUDIT_FILE = "notifications.csv"
CLOSED_FILE = "writer.closed.json"
AUDIT_SEAL = "notification.provenance.json"
RECEIPT_FILE = "device_receipts.csv"
RECEIPT_SEAL = "device_receipts.provenance.json"
SCHEMA = "1.0"
CLOCK_STATES = ("UNKNOWN", "SYNCHRONIZED", "UNSYNCHRONIZED")
REQUEST_OUTCOMES = ("API_ACCEPTED", "API_FAILED", "API_TIMEOUT")
OPPORTUNITY_OUTCOMES = ("ELIGIBLE", "SUPPRESSED_COOLDOWN", "SUPPRESSED_DUPLICATE", "NOT_ELIGIBLE")
SAFETY_STATES = ("NORMAL", "EARLY WARNING", "THRESHOLD ALERT", "SENSOR ERROR")
IF_STATES = ("NORMAL", "ANOMALY", "NOT READY", "MODEL_UNAVAILABLE", "SENSOR ERROR")
UTC_FIELDS = (
    "decision_timestamp_utc", "observation_timestamp_utc", "eligibility_timestamp_utc",
    "request_start_timestamp_utc", "response_timestamp_utc",
)
DURATIONS = ("observation_delay_ms", "notification_dispatch_delay_ms", "api_response_time_ms",
             "notification_api_latency_ms", "verified_end_to_end_ms")
AUDIT_FIELDS = (
    "notification_id", "dispatch_id", "record_type", "channel", "trial_id", "scenario_id", "sample_index", "sample_id",
    "notification_type", "previous_status", "current_status", "if_status", "safety_status", "correlation_status",
    "clock_sync_status", "timing_status", *UTC_FIELDS, *DURATIONS[:-1], "telegram_message_id",
    "attempt_number", "outcome", "device_receipt_status", "suppression_reason", "error_category",
    "model_sha256", "preprocessing_policy_id",
)
RECEIPT_FIELDS = (
    "notification_id", "dispatch_id", "telegram_message_id", "receipt_timestamp_utc", "measurement_method",
    "clock_sync_status", "timestamp_uncertainty_ms", "evidence_reference", "notes",
)


def stamp(value) -> str:
    if value is None:
        return ""
    try:
        return explicit_utc(str(value)).isoformat()
    except (ValueError, TypeError, OverflowError):
        return ""


def _identifier(value) -> str:
    raw = str(value)
    return raw if 0 < len(raw) <= 20 and raw.isascii() and raw.isdecimal() else ""


def _allowed(value, states) -> str:
    raw = str(value)
    return raw if raw in states else ""


def cross_process_metrics(row: dict) -> dict:
    stamps = [stamp(row.get(key)) for key in UTC_FIELDS]
    parsed = [explicit_utc(value) if value else None for value in stamps]
    known = [value for value in parsed if value is not None]
    if any(a > b for a, b in zip(known, known[1:])):
        status = "INVALID_TIMESTAMP_ORDER"
    elif row.get("correlation_status") != "CORRELATED":
        status = "CORRELATION_UNAVAILABLE"
    elif not parsed[0]:
        status = "MISSING_DECISION_TIMESTAMP"
    elif row.get("clock_sync_status") != "SYNCHRONIZED":
        status = "CLOCK_SYNC_UNVERIFIED"
    else:
        status = "VALID"
    decision = parsed[0]
    keys = (DURATIONS[0], DURATIONS[1], DURATIONS[3])
    return {
        "timing_status": status,
        **{key: (end - decision).total_seconds() * 1000 if status == "VALID" and end is not None else None
           for key, end in zip(keys, (parsed[1], parsed[3], parsed[4]))},
    }


class NotificationAudit:
    """One writer; close only after the synchronous dispatch loop has drained."""

    def __init__(self, directory: Path, *, trial_dir: Path | None = None, clock_sync_status: str = "UNKNOWN"):
        if clock_sync_status not in CLOCK_STATES:
            raise ValueError("Invalid notification clock synchronization status")
        self.directory = directory
        self.trial_dir = trial_dir.resolve() if trial_dir is not None else None
        self.manifest = read_trial_manifest(self.trial_dir) if self.trial_dir is not None else {}
        self.clock_sync_status = clock_sync_status
        self.count = 0

    def __enter__(self):
        self.lock = AcquisitionLock(self.directory / "writer.lock")
        self.lock.__enter__()
        try:
            self.stream = (self.directory / AUDIT_FILE).open("x", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.stream, AUDIT_FIELDS)
            self.writer.writeheader()
            self.stream.flush()
        except BaseException:
            if hasattr(self, "stream"):
                self.stream.close()
            self.lock.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.stream.close()
            if exc_type is None:
                write_new_json(self.directory / CLOSED_FILE, {
                    "schema_version": SCHEMA, "closed_utc": utc_now(), "record_count": self.count,
                    "trial_id": self.manifest.get("trial_id"), "ledger_sha256": sha256_file(self.directory / AUDIT_FILE),
                })
        finally:
            self.lock.__exit__(exc_type, exc, traceback)

    def context(self, row, feed_path: str | None, observed, *, channel="AUTOMATIC", notification_type=""):
        record = {
            "notification_id": uuid4().hex, "channel": channel, "notification_type": notification_type,
            "observation_timestamp_utc": stamp(observed), "clock_sync_status": self.clock_sync_status,
            "correlation_status": "CORRELATION_UNAVAILABLE", "device_receipt_status": "DELIVERY_UNCONFIRMED",
        }
        if row is None:
            return record
        record.update(safety_status=_allowed(row.get("safety_status"), SAFETY_STATES),
                      if_status=_allowed(row.get("if_status"), IF_STATES))
        if self.trial_dir is None or feed_path is None or Path(feed_path) != self.trial_dir / "samples.csv":
            return record
        manifest = self.manifest
        index = _identifier(row.get("sample_index"))
        if (not index or row.get("source") != "SENSOR" or row.get("trial_id") != manifest["trial_id"]
                or row.get("scenario_id") != manifest["scenario_id"]):
            return record
        record.update(
            trial_id=manifest["trial_id"], scenario_id=manifest["scenario_id"], sample_index=index,
            sample_id=_identifier(row.get("sample_id")), correlation_status="CORRELATED",
            decision_timestamp_utc=stamp(row.get("decision_timestamp")),
            model_sha256=manifest.get("model_sha256"), preprocessing_policy_id=manifest.get("preprocessing_policy_id"),
        )
        return record

    def append(self, record: dict):
        self.writer.writerow({**record, **cross_process_metrics(record)})
        self.stream.flush()
        self.count += 1


def _trial_inputs(trial: Path) -> tuple[dict, dict]:
    manifest = read_trial_manifest(trial)
    if manifest.get("trial_status") != "COMPLETED":
        raise ValueError("Notification finalization requires a completed trial")
    seal = verify_trial_integrity(trial, manifest)
    if seal is None:
        raise ValueError("Notification finalization requires a sealed trial")
    return manifest, {
        "trial_id": manifest["trial_id"], "scenario_id": manifest["scenario_id"],
        "samples_sha256": seal["samples_sha256"], "manifest_sha256": seal["manifest_sha256"],
        "model_sha256": manifest.get("model_sha256"), "preprocessing_policy_id": manifest.get("preprocessing_policy_id"),
    }


def _validate_rows(trial: Path, inputs: dict, rows: list[dict]) -> None:
    samples = {row["sample_index"]: row for row in read_csv_rows(trial / "samples.csv", EXPERIMENT_FIELDS)}
    previous = {}
    attempts = {}
    for row in rows:
        if row["correlation_status"] == "CORRELATED":
            sample = samples.get(row["sample_index"])
            if (sample is None or sample["source"] != "SENSOR" or any(
                row[key] != sample[key] or row[key] != inputs[key] for key in ("trial_id", "scenario_id")
            ) or any(row[key] != (inputs[key] or "") for key in ("model_sha256", "preprocessing_policy_id"))
                    or row["decision_timestamp_utc"] != stamp(sample["decision_timestamp"])
                    or row["sample_id"] != _identifier(sample.get("sample_id"))
                    or row["safety_status"] != _allowed(sample["safety_status"], SAFETY_STATES)
                    or row["if_status"] != _allowed(sample["if_status"], IF_STATES)):
                raise ValueError("Notification correlation disagrees with the sealed originating sample")
        elif row["correlation_status"] != "CORRELATION_UNAVAILABLE" or any(
            row[key] for key in ("trial_id", "scenario_id", "sample_index", "sample_id",
                                 "decision_timestamp_utc", "model_sha256", "preprocessing_policy_id")
        ):
            raise ValueError("Unresolved notification must not claim an originating sample")
        if row["channel"] not in ("AUTOMATIC", "COMMAND") or row["clock_sync_status"] not in CLOCK_STATES:
            raise ValueError("Unsupported notification channel or clock status")
        if not row["notification_id"] or row["device_receipt_status"] != "DELIVERY_UNCONFIRMED":
            raise ValueError("Notification ledger cannot claim device receipt")
        metrics = cross_process_metrics(row)
        if row["timing_status"] != metrics["timing_status"] or any(
            (float(row[key]) if row[key] else None) != result for key, result in metrics.items() if key != "timing_status"
        ):
            raise ValueError("Notification timing fields disagree with recorded timestamps")
        identifier = row["notification_id"]
        if row["record_type"] == "OPPORTUNITY":
            if row["outcome"] not in OPPORTUNITY_OUTCOMES or identifier in previous:
                raise ValueError("Invalid or duplicate notification opportunity")
            previous[identifier] = row
        elif row["record_type"] == "ATTEMPT":
            dispatch = row["dispatch_id"]
            origin = previous.get(identifier)
            if (origin is None or origin["outcome"] != "ELIGIBLE" or not dispatch
                    or row["outcome"] not in REQUEST_OUTCOMES):
                raise ValueError("Notification attempt requires an eligible opportunity")
            if any(row[key] != origin[key] for key in (
                "channel", "trial_id", "scenario_id", "sample_index", "sample_id", "notification_type",
                "correlation_status", "decision_timestamp_utc", "observation_timestamp_utc", "eligibility_timestamp_utc",
            )):
                raise ValueError("Notification attempt changes the opportunity identity")
            previous_attempt = attempts.get(dispatch, (identifier, 0, None))
            number = int(row["attempt_number"])
            if previous_attempt[0] != identifier or number != previous_attempt[1] + 1 or previous_attempt[2] == "API_ACCEPTED":
                raise ValueError("Invalid attempt sequence")
            attempts[dispatch] = (identifier, number, row["outcome"])
            if row["channel"] == "AUTOMATIC" and row["outcome"] == "API_ACCEPTED" and not _identifier(row["telegram_message_id"]):
                raise ValueError("Accepted automatic send requires a Telegram message ID")
            if row["api_response_time_ms"] and (
                not math.isfinite(float(row["api_response_time_ms"])) or float(row["api_response_time_ms"]) < 0
                or not row["response_timestamp_utc"]
            ):
                raise ValueError("Invalid monotonic API response time")
        else:
            raise ValueError("Invalid notification audit record type")


def finalize_notifications(trial: Path) -> Path:
    directory = trial / AUDIT_DIR
    with AcquisitionLock(directory / "writer.lock"):
        _, inputs = _trial_inputs(trial)
        if not (directory / CLOSED_FILE).is_file():
            raise ValueError("The notification writer must close gracefully before finalization")
        closed = read_json(directory / CLOSED_FILE)
        if (closed.get("schema_version"), closed.get("trial_id")) != (SCHEMA, inputs["trial_id"]):
            raise ValueError("Notification writer close record identity mismatch")
        ledger = directory / AUDIT_FILE
        digest = verify_sha256(ledger, closed.get("ledger_sha256"))
        rows = list(read_csv_rows(ledger, AUDIT_FIELDS))
        if len(rows) != closed.get("record_count"):
            raise ValueError("Notification ledger count mismatch")
        _validate_rows(trial, inputs, rows)
        verify_sha256(ledger, digest)
        path = directory / AUDIT_SEAL
        write_new_json(path, {
            "schema_version": SCHEMA, "finalized_utc": utc_now(), **inputs,
            "notification_ledger_sha256": digest, "writer_close_sha256": sha256_file(directory / CLOSED_FILE),
            "record_count": len(rows),
        })
        return path


def verified_notifications(trial: Path) -> tuple[dict, list[dict]]:
    directory = trial / AUDIT_DIR
    seal_path = directory / AUDIT_SEAL
    if not seal_path.is_file():
        if (directory / AUDIT_FILE).exists() or (directory / CLOSED_FILE).exists():
            raise ValueError("Notification ledger exists without a finalization seal")
        return {"status": "UNAVAILABLE"}, []
    _, inputs = _trial_inputs(trial)
    seal = read_json(seal_path)
    if seal.get("schema_version") != SCHEMA or any(seal.get(key) != value for key, value in inputs.items()):
        raise ValueError("Notification seal trial or configuration mismatch")
    verify_sha256(directory / CLOSED_FILE, seal.get("writer_close_sha256"))
    verify_sha256(directory / AUDIT_FILE, seal.get("notification_ledger_sha256"))
    rows = list(read_csv_rows(directory / AUDIT_FILE, AUDIT_FIELDS))
    if len(rows) != seal.get("record_count"):
        raise ValueError("Notification ledger count mismatch")
    _validate_rows(trial, inputs, rows)
    verify_sha256(directory / AUDIT_FILE, seal.get("notification_ledger_sha256"))
    return {**seal, "status": "VERIFIED", "notification_seal_sha256": sha256_file(seal_path)}, rows


def _receipt_rows(path: Path, notifications: list[dict]) -> dict:
    accepted = {(row["notification_id"], row["dispatch_id"], row["telegram_message_id"]): row
                for row in notifications if row["channel"] == "AUTOMATIC" and row["outcome"] == "API_ACCEPTED"}
    result = {}
    for row in read_csv_rows(path, RECEIPT_FIELDS):
        identity = (row["notification_id"], row["dispatch_id"], row["telegram_message_id"])
        attempt = accepted.get(identity)
        if attempt is None or identity in result:
            raise ValueError("Device receipt requires a distinct matching accepted notification dispatch and message")
        if row["measurement_method"] not in ("MANUAL_OBSERVER", "INDEPENDENT_DEVICE_LOG", "INDEPENDENT_VIDEO"):
            raise ValueError("Device receipt method must be independent")
        if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,79}", row["evidence_reference"])
                or row["notes"] not in ("", "CLOCK_OBSERVATION")
                or row["clock_sync_status"] != "SYNCHRONIZED"):
            raise ValueError("Device receipt requires evidence and a synchronized device clock")
        receipt_stamp = stamp(row["receipt_timestamp_utc"])
        if not receipt_stamp:
            raise ValueError("Device receipt requires a valid UTC timestamp with an explicit offset")
        try:
            uncertainty = float(row["timestamp_uncertainty_ms"])
        except (TypeError, ValueError):
            raise ValueError("Device receipt timestamp uncertainty must be finite and nonnegative") from None
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("Device receipt timestamp uncertainty must be finite and nonnegative")
        receipt = explicit_utc(receipt_stamp)
        if not attempt["request_start_timestamp_utc"] or receipt < explicit_utc(attempt["request_start_timestamp_utc"]):
            raise ValueError("Device receipt precedes dispatch or dispatch time is unavailable")
        decision = attempt["decision_timestamp_utc"]
        result[identity] = {
            "verified_end_to_end_ms": (receipt - explicit_utc(decision)).total_seconds() * 1000
            if decision and attempt["timing_status"] == "VALID" else None,
            "timestamp_uncertainty_ms": uncertainty,
        }
    return result


def import_receipts(trial: Path, external: Path) -> Path:
    directory = trial / AUDIT_DIR
    with AcquisitionLock(directory / "writer.lock"):
        inputs, notifications = verified_notifications(trial)
        if inputs["status"] != "VERIFIED":
            raise ValueError("Finalize notification audit before importing device receipts")
        payload = external.read_bytes()
        digest = sha256_file(external)
        _receipt_rows(external, notifications)
        verify_sha256(external, digest)
        if external.read_bytes() != payload:
            raise ValueError("Device receipt source changed during import")
        output = directory / RECEIPT_FILE
        with output.open("xb") as stream:
            stream.write(payload)
        write_new_json(directory / RECEIPT_SEAL, {
            "schema_version": SCHEMA, "notification_seal_sha256": inputs["notification_seal_sha256"],
            "receipt_ledger_sha256": sha256_file(output), "imported_utc": utc_now(),
        })
        return output


def verified_receipts(trial: Path, inputs: dict, notifications: list[dict]) -> tuple[dict, dict]:
    directory = trial / AUDIT_DIR
    seal = directory / RECEIPT_SEAL
    if not seal.exists():
        if (directory / RECEIPT_FILE).exists():
            raise ValueError("Device receipt ledger is missing its seal")
        return {}, {}
    record = read_json(seal)
    if record.get("schema_version") != SCHEMA or record.get("notification_seal_sha256") != inputs.get("notification_seal_sha256"):
        raise ValueError("Device receipt seal does not match the notification audit")
    verify_sha256(directory / RECEIPT_FILE, record.get("receipt_ledger_sha256"))
    receipts = _receipt_rows(directory / RECEIPT_FILE, notifications)
    verify_sha256(directory / RECEIPT_FILE, record.get("receipt_ledger_sha256"))
    return record, receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("finalize").add_argument("trial", type=Path)
    receipts = commands.add_parser("import-receipts")
    receipts.add_argument("trial", type=Path)
    receipts.add_argument("external_csv", type=Path)
    args = parser.parse_args()
    try:
        print(finalize_notifications(args.trial) if args.command == "finalize" else import_receipts(args.trial, args.external_csv))
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
