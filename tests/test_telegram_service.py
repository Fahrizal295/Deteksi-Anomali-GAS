from datetime import datetime, timedelta, timezone
from urllib.error import URLError

import pandas as pd

from src.acquisition_service import _write_row
from src.models import SensorReading
from src.sensor_pipeline import SensorPipeline
from src.telegram_service import (
    NotificationManager,
    TelegramApiError,
    TelegramService,
    TelegramSettings,
    freshness_state,
)


class FakeTelegramApi:
    def __init__(self, updates=None):
        self.updates = list(updates or [])
        self.sent = []
        self.edited = []
        self.answered = []
        self.calls = 0

    def get_updates(self, offset, timeout):
        self.calls += 1
        return self.updates

    def send_message(self, chat_id, text, reply_markup=None, parse_mode="HTML"):
        self.sent.append((str(chat_id), text, reply_markup, parse_mode))

    def edit_message_text(self, chat_id, message_id, text, reply_markup=None, parse_mode="HTML"):
        self.edited.append((str(chat_id), message_id, text, reply_markup, parse_mode))

    def answer_callback_query(self, callback_query_id, text=None):
        self.answered.append((str(callback_query_id), text))


def write_live_csv(path, *, timestamp="2026-01-01T00:00:00Z", valid=True, safety="NORMAL", if_status="NOT_TRAINED", is_anomaly=""):
    pd.DataFrame([{
        "timestamp": timestamp,
        "co_ppm": 0.5 if valid else "",
        "co2_ppm": 390 if valid else "",
        "co_ma": 0.5 if valid else "",
        "co2_ma": 390 if valid else "",
        "temperature_c": 25,
        "humidity_rh": 50,
        "anomaly_score": "",
        "is_anomaly": is_anomaly,
        "if_status": if_status,
        "model_status": "NOT_TRAINED",
        "safety_status": safety,
        "valid": str(valid),
        "source": "SENSOR",
    }]).to_csv(path, index=False)


def test_settings_require_token_and_allowed_chat_id(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123, 456")
    settings = TelegramSettings.from_environment()
    assert settings.allowed_chat_ids == frozenset({"123", "456"})
    assert settings.token == "test-token"


def test_commands_are_authorized_use_html_and_refresh_keyboard(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path, timestamp="2026-01-01T00:00:00Z")
    api = FakeTelegramApi([{"update_id": 1, "message": {"chat": {"id": 123}, "text": "/status"}}])
    service = TelegramService(api, [123], csv_path, now_fn=lambda: datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc))

    service.poll_once(timeout=1)

    assert len(api.sent) == 1
    assert "<b>🏠 CABIN GAS MONITORING</b>" in api.sent[0][1]
    assert "<b>0.50 ppm</b>" in api.sent[0][1]
    assert api.sent[0][2]["inline_keyboard"][0][0]["callback_data"] == "refresh_status"
    assert api.sent[0][3] == "HTML"


def test_keyboard_labels_are_two_columns_and_three_rows():
    from src import telegram_service

    keyboard = telegram_service._keyboard()["keyboard"]
    assert keyboard == [
        ["📊 Cek Status", "🔍 Deteksi Anomali"],
        ["💨 Gas CO", "🌿 Gas CO₂"],
        ["📋 Riwayat", "ℹ️ Bantuan"],
    ]


def test_keyboard_labels_keep_slash_command_compatibility(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    service = TelegramService(
        FakeTelegramApi(), [123], csv_path,
        now_fn=lambda: datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
    )
    assert "CABIN GAS MONITORING" in service.handle_command(123, "📊 Cek Status")
    assert "Isolation Forest" in service.handle_command(123, "🔍 Deteksi Anomali")
    assert "Gas CO" in service.handle_command(123, "/co")
    assert "CO₂" in service.handle_command(123, "/co2")
    assert "/history" in service.handle_command(123, "/help")


def test_unauthorized_chat_is_ignored(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    api = FakeTelegramApi([{"update_id": 1, "message": {"chat": {"id": 999}, "text": "/status"}}])
    service = TelegramService(api, [123], csv_path)
    service.poll_once(timeout=1)
    assert api.sent == []


def test_status_commands_report_stale_without_current_values(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    service = TelegramService(
        FakeTelegramApi(), [123], csv_path, stale_after_seconds=3,
        now_fn=lambda: datetime(2026, 1, 1, 0, 0, 10, tzinfo=timezone.utc),
    )
    stale = service.handle_command(123, "/status")
    assert "🟡 STALE" in stale
    assert "CO: <b>- ppm</b>" in stale
    assert "Isolation Forest: ⚪ OFFLINE" in stale
    assert "Kualitas sensor: 🟡 STALE DATA" in stale


def test_status_html_escapes_dynamic_values_and_formats_wib(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    frame = pd.read_csv(csv_path)
    frame.loc[0, "if_status"] = "<ANOMALY>"
    frame.loc[0, "model_status"] = "<MODEL>&"
    frame.to_csv(csv_path, index=False)
    service = TelegramService(
        FakeTelegramApi(), [123], csv_path,
        now_fn=lambda: datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
    )
    message = service.handle_command(123, "/status")
    assert "&lt;MODEL&gt;&amp;" in message
    assert "&lt;ANOMALY&gt;" in message
    assert "07:00:00 WIB" in message
    assert "<MODEL>" not in message


def test_telegram_ignores_live_feed_with_non_sensor_provenance(tmp_path):
    path = tmp_path / "live.csv"
    write_live_csv(path)
    frame = pd.read_csv(path)
    frame.loc[0, "source"] = "DUMMY"
    frame.to_csv(path, index=False)
    api = FakeTelegramApi()
    service = TelegramService(api, [123], path, now_fn=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert "OFFLINE" in service.handle_command(123, "/status")
    assert service.process_notifications() == []
    assert not api.sent


def test_sensor_threshold_and_recovery_reach_telegram_mock_from_live_feed(tmp_path):
    path = tmp_path / "live.csv"
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = [start]
    api = FakeTelegramApi()
    service = TelegramService(api, [123], path, now_fn=lambda: clock[0])
    pipeline = SensorPipeline(None)
    for index, co in enumerate((8.0, 35.0, 8.0)):
        clock[0] = start + timedelta(seconds=index)
        row = pipeline.process(SensorReading(clock[0], index, co, 450, co2_status=0))
        _write_row(path, row)
        service.run_forever(poll_timeout=0, max_iterations=1)
    assert len(api.sent) == 2
    assert "BAHAYA" in api.sent[0][1]
    assert "KEMBALI NORMAL" in api.sent[1][1]
    assert all("SENSOR" in item[1] for item in api.sent)


def test_callback_refresh_authorizes_answers_and_edits_message(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    api = FakeTelegramApi()
    service = TelegramService(api, [123], csv_path, now_fn=lambda: datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc))
    update = {"callback_query": {"id": "cb-1", "data": "refresh_status", "message": {"message_id": 9, "chat": {"id": 123}}}}

    assert service.handle_update(update) is True
    assert api.answered == [("cb-1", "Memperbarui status...")]
    assert api.edited[0][0:2] == ("123", 9)
    assert api.edited[0][3]["inline_keyboard"]
    assert api.edited[0][4] == "HTML"


def test_unauthorized_callback_is_rejected_without_edit(tmp_path):
    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    api = FakeTelegramApi()
    service = TelegramService(api, [123], csv_path)
    update = {"callback_query": {"id": "cb-2", "data": "refresh_status", "message": {"message_id": 9, "chat": {"id": 999}}}}
    assert service.handle_update(update) is False
    assert api.edited == []
    assert api.answered == []


def test_callback_unknown_action_is_acknowledged(tmp_path):
    api = FakeTelegramApi()
    service = TelegramService(api, [123], tmp_path / "missing.csv")
    update = {"callback_query": {"id": "cb-3", "data": "other", "message": {"message_id": 9, "chat": {"id": 123}}}}
    assert service.handle_update(update) is True
    assert api.answered == [("cb-3", "Memperbarui status...")]
    assert api.edited == []


def test_message_not_modified_does_not_stop_service(tmp_path):
    class UnchangedApi(FakeTelegramApi):
        def edit_message_text(self, *args, **kwargs):
            raise TelegramApiError("Telegram API rejected editMessageText: Bad Request: message is not modified")

    csv_path = tmp_path / "live.csv"
    write_live_csv(csv_path)
    service = TelegramService(UnchangedApi(), [123], csv_path)
    update = {"callback_query": {"id": "cb-4", "data": "refresh_status", "message": {"message_id": 9, "chat": {"id": 123}}}}
    assert service.handle_update(update) is True


def row(*, safety="NORMAL", anomaly=False, timestamp="t", source="SENSOR"):
    return pd.Series({
        "timestamp": timestamp,
        "sample_id": timestamp,
        "safety_status": safety,
        "if_status": "ANOMALY" if anomaly else "NORMAL",
        "is_anomaly": str(anomaly),
        "valid": "True",
        "co_ppm": 0.5,
        "co2_ppm": 390,
        "source": source,
    })


def test_notifications_skip_initial_row_cooldown_and_danger_escalation():
    manager = NotificationManager(cooldown_seconds=60, error_grace_seconds=2)
    assert manager.observe(row(timestamp="1"), state="LIVE", now=0, row_key="1") == []
    warning = manager.observe(row(safety="EARLY WARNING", timestamp="2"), state="LIVE", now=1, row_key="2")
    repeated = manager.observe(row(safety="EARLY WARNING", timestamp="3"), state="LIVE", now=30, row_key="3")
    danger = manager.observe(row(safety="THRESHOLD ALERT", timestamp="4"), state="LIVE", now=31, row_key="4")
    assert warning and warning[0][0] == "WARNING"
    assert "WASPADA" in warning[0][1]
    assert repeated == []
    assert danger and danger[0][0] == "DANGER"
    assert "BAHAYA" in danger[0][1]


def test_anomaly_normal_recovery_and_sensor_provenance():
    manager = NotificationManager(cooldown_seconds=60)
    manager.observe(row(timestamp="1"), state="LIVE", now=0, row_key="1")
    anomaly = manager.observe(row(anomaly=True, timestamp="2"), state="LIVE", now=1, row_key="2")
    recovery = manager.observe(row(timestamp="3"), state="LIVE", now=2, row_key="3")
    assert anomaly and anomaly[0][0] == "ANOMALY"
    assert "SENSOR" in anomaly[0][1]
    assert recovery and recovery[0][0] == "NORMAL"


def test_sensor_error_requires_grace_period_and_recovers():
    manager = NotificationManager(cooldown_seconds=60, error_grace_seconds=10)
    manager.observe(row(timestamp="1"), state="LIVE", now=0, row_key="1")
    assert manager.observe(row(safety="SENSOR ERROR", timestamp="2"), state="LIVE", now=1, row_key="2") == []
    error = manager.observe(row(safety="SENSOR ERROR", timestamp="3"), state="LIVE", now=11, row_key="3")
    recovery = manager.observe(row(timestamp="4"), state="LIVE", now=12, row_key="4")
    assert error and error[0][0] == "SENSOR_ERROR"
    assert recovery and recovery[0][0] == "NORMAL"


def test_freshness_states():
    now = pd.Timestamp("2026-01-01T00:00:10Z")
    assert freshness_state(pd.DataFrame(), now=now) == ("OFFLINE", None)
    assert freshness_state(pd.DataFrame({"timestamp": ["2026-01-01T00:00:09Z"]}), now=now, stale_after_seconds=3) == ("LIVE", 1.0)
    assert freshness_state(pd.DataFrame({"timestamp": ["2026-01-01T00:00:00Z"]}), now=now, stale_after_seconds=3) == ("STALE", 10.0)


def test_connection_failure_uses_backoff_without_touching_csv(tmp_path):
    class FailingApi(FakeTelegramApi):
        def get_updates(self, offset, timeout):
            raise TelegramApiError("temporary network failure")

    sleeps = []
    service = TelegramService(FailingApi(), [123], tmp_path / "missing.csv")
    service.run_forever(max_iterations=2, sleep_fn=sleeps.append)
    assert sleeps == [1.0, 2.0]


def test_bot_api_client_retries_without_logging_token(monkeypatch):
    from src import telegram_service

    sleeps = []
    calls = []

    def failing_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        raise URLError("offline")

    monkeypatch.setattr(telegram_service, "urlopen", failing_urlopen)
    client = telegram_service.TelegramBotClient("secret-token", max_retries=2, sleep_fn=sleeps.append)
    try:
        client.get_updates(None, 1)
    except TelegramApiError as exc:
        message = str(exc)
    else:
        raise AssertionError("Telegram request should fail")
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert "secret-token" not in message
