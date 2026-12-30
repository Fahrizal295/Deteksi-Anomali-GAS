import csv
import json
from datetime import datetime, timedelta, timezone
from urllib.error import URLError

import pandas as pd
import plotly.graph_objects as go
import pytest

from src import telegram_service
from src.config import DEFAULT_CONFIG
from src.evaluation_report import generate_report
from src.experiment_logging import INSTRUMENTATION_FIELDS, open_experiment
from src.ground_truth import create_trial_events, label_trial, read_csv_rows
from src.offline_evaluation import evaluate_trials
from src.performance_evaluation import evaluate_performance
from src.provenance import OUTPUT_PROVENANCE, sha256_file, verify_evaluation
from src.telegram_audit import (
    AUDIT_DIR, AUDIT_FIELDS, AUDIT_FILE, RECEIPT_FIELDS, NotificationAudit, cross_process_metrics,
    finalize_notifications, import_receipts, verified_notifications,
)
from src.telegram_evaluation import evaluate_notifications
from src.telegram_service import NotificationManager, TelegramApiError, TelegramBotClient, TelegramService
from tests.test_performance_evaluation import make_trial, read_csv

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(seconds):
    return START + timedelta(seconds=seconds)


class Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload if isinstance(self.payload, bytes) else json.dumps(self.payload).encode()


@pytest.mark.parametrize(("payload", "status", "category"), [
    ({"ok": True, "result": {"message_id": 21}}, "API_ACCEPTED", None),
    ({"ok": False, "description": "Private text secret-token 123456"}, "API_FAILED", "API_REJECTED"),
    (TimeoutError("https://api.telegram.org/botsecret-token/"), "API_TIMEOUT", "TIMEOUT"),
    (URLError("secret-token"), "API_FAILED", "NETWORK_ERROR"),
    (b"<malformed>", "API_FAILED", "INVALID_API_RESPONSE"),
    ({"ok": True, "result": {}}, "API_FAILED", "INVALID_API_RESPONSE"),
])
def test_api_attempt_outcomes_and_redaction(monkeypatch, payload, status, category):
    def respond(*args, **kwargs):
        if isinstance(payload, Exception):
            raise payload
        return Response(payload)

    monkeypatch.setattr(telegram_service, "urlopen", respond)
    events = []
    clock = iter((0, 20_000_000))
    client = TelegramBotClient("secret-token", max_retries=0, now_fn=lambda: at(1), clock_ns=lambda: next(clock))
    if category is None:
        client.send_message("123456", "Private text", attempt_observer=events.append)
    else:
        with pytest.raises(TelegramApiError) as error:
            client.send_message("123456", "Private text", attempt_observer=events.append)
        assert error.value.__cause__ is None and error.value.__context__ is None
        assert "secret-token" not in str(error.value)
    event, = events
    assert (event["outcome"], event["error_category"]) == (status, category)
    if isinstance(payload, Exception):
        assert event["api_response_time_ms"] is None and event["response_timestamp_utc"] == ""
    else:
        assert event["api_response_time_ms"] == 20
    assert all(secret not in str(events) for secret in ("Private text", "secret-token", "123456", "https://"))


def test_acceptance_without_message_identity_is_not_retried(monkeypatch):
    attempts = []
    monkeypatch.setattr(telegram_service, "urlopen", lambda *a, **kw: Response({"ok": True, "result": {}}))
    client = TelegramBotClient("fixture-secret", max_retries=3, sleep_fn=lambda _: pytest.fail("New retry"))
    with pytest.raises(TelegramApiError):
        client.send_message("1", "private", attempt_observer=attempts.append)
    assert len(attempts) == 1 and attempts[0]["outcome"] == "API_FAILED"


def sample(seconds, safety, *, decision=True):
    return {**dict.fromkeys(INSTRUMENTATION_FIELDS), "source": "SENSOR", "valid": safety != "SENSOR ERROR",
            "timestamp": at(seconds), "decision_timestamp": at(seconds) if decision else None,
            "co_ppm": 40, "co2_ppm": 600, "feature_ready": False, "model_status": "MODEL_UNAVAILABLE",
            "if_status": "MODEL_UNAVAILABLE", "safety_status": safety}


@pytest.fixture
def audited_trial(tmp_path, monkeypatch):
    name = "test-telegram"
    trial = tmp_path / name
    fake_now = at(0.5)
    events = iter([TimeoutError("secret-token"), {"ok": True, "result": {"message_id": 99}}])

    def respond(request, **kwargs):
        if request.full_url.endswith("/getUpdates"):
            return Response({"ok": True, "result": []})
        value = next(events)
        if isinstance(value, Exception):
            raise value
        return Response(value)

    monkeypatch.setattr(telegram_service, "urlopen", respond)
    with open_experiment(trial_id=name, scenario_id="S2", source="SENSOR", config=DEFAULT_CONFIG,
                         model_status="MODEL_UNAVAILABLE", model_path=tmp_path / "none.joblib", root=tmp_path) as logger:
        with NotificationAudit(trial / AUDIT_DIR, trial_dir=trial, clock_sync_status="SYNCHRONIZED") as audit:
            count = iter(range(0, 1_000_000_000, 25_000_000))
            client = TelegramBotClient("secret-token", max_retries=1, sleep_fn=lambda _: None,
                                       now_fn=lambda: fake_now, clock_ns=lambda: next(count))
            service = TelegramService(client, ["87654"], trial / "samples.csv", now_fn=lambda: fake_now,
                                      notification_audit=audit)
            logger.write_sample(sample(0, "NORMAL"))
            service.run_forever(max_iterations=1, poll_timeout=0)
            logger.write_sample(sample(1, "THRESHOLD ALERT"))
            fake_now = at(1.5)
            service.run_forever(max_iterations=2, poll_timeout=0)
            with pytest.raises(RuntimeError, match="lock"):
                finalize_notifications(trial)
    create_trial_events(trial)
    label_trial(trial)
    manifest_before = (trial / "manifest.json").read_bytes()
    finalize_notifications(trial)
    assert (trial / "manifest.json").read_bytes() == manifest_before
    return trial


def test_sealed_trial_attempts_and_device_receipt_metrics(tmp_path, audited_trial):
    trial = audited_trial
    provenance, rows = verified_notifications(trial)
    attempts = [row for row in rows if row["record_type"] == "ATTEMPT"]
    assert [row["outcome"] for row in attempts] == ["API_TIMEOUT", "API_ACCEPTED"]
    assert [row["attempt_number"] for row in attempts] == ["1", "2"]
    assert len({row["notification_id"] for row in attempts}) == len({row["dispatch_id"] for row in attempts}) == 1
    accepted = attempts[1]
    assert (accepted["sample_index"], accepted["correlation_status"], accepted["device_receipt_status"]) == (
        "1", "CORRELATED", "DELIVERY_UNCONFIRMED",
    )
    assert float(accepted["notification_api_latency_ms"]) == 500
    assert float(accepted["api_response_time_ms"]) == 25
    assert "secret-token" not in (trial / AUDIT_DIR / AUDIT_FILE).read_text()
    assert "87654" not in (trial / AUDIT_DIR / AUDIT_FILE).read_text()
    assert provenance["notification_ledger_sha256"] == sha256_file(trial / AUDIT_DIR / AUDIT_FILE)
    before = evaluate_notifications([trial], tmp_path / "before-receipt")
    aggregate, = read_csv(before / "telegram_latency_summary.csv", scope="overall", channel="AUTOMATIC")
    expected = {"api_acceptance_rate": "0.5", "api_attempts": "2", "api_failed": "0", "api_timeout": "1",
                "eligible_notifications": "1", "suppressed_duplicate": "1", "unique_notification_count": "1",
                "verified_device_receipts": "0", "verified_end_to_end_ms_mean": ""}
    assert {key: aggregate[key] for key in expected} == expected
    external = tmp_path / "external.csv"
    record = {
        **{key: accepted[key] for key in ("notification_id", "dispatch_id", "telegram_message_id")},
        "receipt_timestamp_utc": at(2).isoformat(), "measurement_method": "INDEPENDENT_VIDEO",
        "clock_sync_status": "SYNCHRONIZED", "timestamp_uncertainty_ms": 50, "evidence_reference": "VID-01",
    }
    with external.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, RECEIPT_FIELDS)
        writer.writeheader()
        writer.writerow({**record, "telegram_message_id": "35"})
    with pytest.raises(ValueError, match="matching accepted notification"):
        import_receipts(trial, external)
    with external.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, RECEIPT_FIELDS)
        writer.writeheader()
        writer.writerow(record)
    import_receipts(trial, external)
    after = evaluate_notifications([trial], tmp_path / "after-receipt")
    aggregate, = read_csv(after / "telegram_latency_summary.csv", scope="trial", channel="AUTOMATIC")
    assert (aggregate["verified_end_to_end_ms_mean"], aggregate["device_receipt_verification_coverage"]) == ("1000.0", "1.0")
    assert verified_notifications(trial)[1] == rows  # receipt import cannot modify the notification audit.
    assert verify_evaluation(after, "telegram")["trials"][trial.name]["receipt_ledger_sha256"] == sha256_file(external)
    receipt_copy = trial / AUDIT_DIR / "device_receipts.csv"
    receipt_copy.write_bytes(receipt_copy.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch for device_receipts.csv"):
        evaluate_notifications([trial], tmp_path / "edited-receipt")


def test_command_and_unauthorized_are_separate_and_unresolved(tmp_path, monkeypatch):
    directory = tmp_path / "ordinary"
    monkeypatch.setattr(telegram_service, "urlopen", lambda *a, **kw: Response({"ok": True, "result": {"message_id": 44}}))
    with NotificationAudit(directory) as audit:
        service = TelegramService(TelegramBotClient("secret"), [123], tmp_path / "no-feed.csv", notification_audit=audit)
        assert not service.handle_update({"message": {"chat": {"id": 999}, "text": "/status credential"}})
        assert service.handle_update({"message": {"chat": {"id": 123}, "text": "/status private"}})
        unknown = audit.context(pd.Series({"trial_id": "guessed", "sample_index": 5}), None, at(1))
        assert unknown["correlation_status"] == "CORRELATION_UNAVAILABLE" and "trial_id" not in unknown
    rows = list(read_csv_rows(directory / AUDIT_FILE, AUDIT_FIELDS))
    assert [row["outcome"] for row in rows] == ["NOT_ELIGIBLE", "ELIGIBLE", "API_ACCEPTED"]
    assert all(row["channel"] == "COMMAND" and row["sample_index"] == "" for row in rows)
    assert "private" not in (directory / AUDIT_FILE).read_text()


def test_clock_order_and_missing_timestamp_are_unavailable():
    row = {"correlation_status": "CORRELATED", "clock_sync_status": "SYNCHRONIZED",
           "observation_timestamp_utc": at(1).isoformat(), "decision_timestamp_utc": at(2).isoformat()}
    assert cross_process_metrics(row)["timing_status"] == "INVALID_TIMESTAMP_ORDER"
    assert cross_process_metrics(row)["observation_delay_ms"] is None
    row["decision_timestamp_utc"] = ""
    assert cross_process_metrics(row)["timing_status"] == "MISSING_DECISION_TIMESTAMP"


def test_transition_audit_preserves_cooldown_escalation_recovery_and_grace():
    manager = NotificationManager(cooldown_seconds=60, error_grace_seconds=5)
    audit = []
    sequence = [(0, "NORMAL"), (1, "EARLY WARNING"), (2, "THRESHOLD ALERT"), (3, "NORMAL"),
                (4, "EARLY WARNING"), (5, "THRESHOLD ALERT"), (6, "SENSOR ERROR"), (10, "SENSOR ERROR"), (12, "SENSOR ERROR")]
    emitted = []
    for tick, safety in sequence:
        row = pd.Series({"safety_status": safety, "valid": True})
        emitted.extend(event for event, _ in manager.observe(row, state="LIVE", now=tick, row_key=str(tick),
                                                            audit=lambda *args: audit.append(args)))
    assert emitted == ["WARNING", "DANGER", "NORMAL", "DANGER", "SENSOR_ERROR"]
    assert any(record[0] == "WARNING" and record[-2] == "SUPPRESSED_COOLDOWN" for record in audit)
    assert sum(record[-1] == "SENSOR_ERROR_GRACE" for record in audit) == 2


def test_tampering_and_legacy_unavailable(tmp_path, audited_trial, make_trial):
    ledger = audited_trial / AUDIT_DIR / AUDIT_FILE
    ledger.write_bytes(ledger.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verified_notifications(audited_trial)
    old = make_trial("no-audit", [{}])
    out = evaluate_notifications([old], tmp_path / "legacy")
    record, = read_csv(out / "telegram_latency_summary.csv", scope="overall", channel="AUTOMATIC")
    assert (record["audit_status"], record["api_acceptance_rate"], record["notification_api_latency_ms_mean"]) == (
        "UNAVAILABLE", "", "",
    )


def test_report_exports_telegram_supplement_and_verifies_provenance(audited_trial, tmp_path, monkeypatch):
    cls = evaluate_trials([audited_trial], tmp_path / "cls")
    perf = evaluate_performance([audited_trial], tmp_path / "perf")
    notifications = evaluate_notifications([audited_trial], tmp_path / "notifications")
    exports = []

    def export(fig, *, format, width, height, scale):
        if "Telegram" in fig.layout.title.text:
            exports.append((format, width, scale))
        return b"fixture-only"

    monkeypatch.setattr(go.Figure, "to_image", export)
    report = generate_report([audited_trial], cls, perf, tmp_path / "report", telegram_dir=notifications,
                             static_formats=("png", "svg"))
    assert {("png", 1500, 2), ("svg", 1500, 1)} <= set(exports)
    assert len(list((report / "tables").glob("*.csv"))) == 7
    assert (report / "telegram" / "functional_latency.md").exists()
    assert "Penerimaan API dan penerimaan perangkat dipisahkan" in (report / "report.html").read_text(encoding="utf-8")
    assert verify_evaluation(report, "report")["upstream"]["telegram"] == sha256_file(notifications / OUTPUT_PROVENANCE)
    summary = notifications / "telegram_latency_summary.csv"
    summary.write_bytes(summary.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Evaluation output SHA-256 mismatch"):
        generate_report([audited_trial], cls, perf, tmp_path / "tampered", telegram_dir=notifications)
