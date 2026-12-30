"""Professional Telegram monitoring service backed by the live acquisition CSV.

The service has no sensor imports. It reads the same CSV as the dashboard and
uses the standard-library HTTP client for Telegram Bot API access.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from http.client import HTTPException
from pathlib import Path
from threading import Event
from typing import Any, Callable, Iterable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
from uuid import uuid4

import pandas as pd

from .live_feed import BASELINE_MODE, read_sensor_feed
from .telegram_audit import AUDIT_DIR, CLOCK_STATES, IF_STATES, SAFETY_STATES, NotificationAudit, stamp


DEFAULT_DATA_FILE = Path("data/live_sensor_readings.csv")
DEFAULT_STALE_AFTER_SECONDS = 3.0
DEFAULT_COOLDOWN_SECONDS = 60.0
DEFAULT_ERROR_GRACE_SECONDS = 60.0
DEFAULT_POLL_TIMEOUT_SECONDS = 25
WIB = ZoneInfo("Asia/Jakarta")

STATUS_BUTTONS = {
    "📊 Cek Status": "/status",
    "🔍 Deteksi Anomali": "/anomaly",
    "💨 Gas CO": "/co",
    "🌿 Gas CO₂": "/co2",
    "📋 Riwayat": "/history",
    "ℹ️ Bantuan": "/help",
}


class TelegramApiError(RuntimeError):
    """Raised when Telegram cannot complete a Bot API request."""


class TelegramApi(Protocol):
    def get_updates(self, offset: int | None, timeout: int) -> list[dict[str, Any]]: ...

    def send_message(
        self,
        chat_id: str,
        text: str,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
    ) -> None: ...

    def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
    ) -> None: ...

    def answer_callback_query(self, callback_query_id: str, text: str | None = None) -> None: ...


@dataclass(frozen=True)
class TelegramSettings:
    token: str
    allowed_chat_ids: frozenset[str]
    data_file: Path = DEFAULT_DATA_FILE
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    error_grace_seconds: float = DEFAULT_ERROR_GRACE_SECONDS
    poll_timeout_seconds: int = DEFAULT_POLL_TIMEOUT_SECONDS

    @classmethod
    def from_environment(cls) -> "TelegramSettings":
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        raw_chat_ids = os.getenv("TELEGRAM_CHAT_ID", "")
        chat_ids = frozenset(item.strip() for item in raw_chat_ids.split(",") if item.strip())
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required")
        if not chat_ids:
            raise ValueError("TELEGRAM_CHAT_ID is required")
        return cls(
            token=token,
            allowed_chat_ids=chat_ids,
            data_file=Path(os.getenv("GAS_DATA_FILE", str(DEFAULT_DATA_FILE))),
            stale_after_seconds=float(os.getenv("TELEGRAM_STALE_AFTER_SECONDS", DEFAULT_STALE_AFTER_SECONDS)),
            cooldown_seconds=float(os.getenv("TELEGRAM_COOLDOWN_SECONDS", DEFAULT_COOLDOWN_SECONDS)),
            error_grace_seconds=float(os.getenv("TELEGRAM_ERROR_GRACE_SECONDS", DEFAULT_ERROR_GRACE_SECONDS)),
            poll_timeout_seconds=int(os.getenv("TELEGRAM_POLL_TIMEOUT_SECONDS", DEFAULT_POLL_TIMEOUT_SECONDS)),
        )


class TelegramBotClient:
    """Bot API client with bounded retries and exponential backoff."""

    def __init__(
        self,
        token: str,
        *,
        request_timeout_seconds: float = 35.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if not token:
            raise ValueError("Telegram token must not be empty")
        self._base_url = f"https://api.telegram.org/bot{token}/"
        self._request_timeout = request_timeout_seconds
        self._max_retries = max(0, max_retries)
        self._sleep = sleep_fn
        self._now = now_fn
        self._clock_ns = clock_ns

    def _request(self, method: str, payload: dict[str, Any], attempt_observer=None) -> dict[str, Any]:
        encoded = urlencode({
            key: json.dumps(value) if isinstance(value, (dict, list)) else value
            for key, value in payload.items()
        }).encode()
        request = Request(self._base_url + method, data=encoded, method="POST")
        last_category = None
        for attempt in range(self._max_retries + 1):
            request_start = stamp(self._now()) if attempt_observer else ""
            start_ns = self._clock_ns() if attempt_observer else None
            response_stamp, elapsed, message_id = "", None, None
            category = None
            retryable = True
            try:
                with urlopen(request, timeout=self._request_timeout) as response:
                    body = response.read()
                    if attempt_observer:
                        elapsed = (self._clock_ns() - start_ns) / 1_000_000
                        response_stamp = stamp(self._now())
                result = json.loads(body.decode("utf-8"))
                if not isinstance(result, dict) or type(result.get("ok")) is not bool:
                    category = "INVALID_API_RESPONSE"
                    retryable = isinstance(result, dict) and not result.get("ok")
                elif not result["ok"]:
                    description = result.get("description")
                    category = ("MESSAGE_IS_NOT_MODIFIED" if method == "editMessageText"
                                and isinstance(description, str) and "message is not modified" in description.lower()
                                else "API_REJECTED")
                elif method == "sendMessage":
                    message = result.get("result")
                    message_id = message.get("message_id") if isinstance(message, dict) else None
                    if type(message_id) is not int or message_id <= 0:
                        category = "INVALID_API_RESPONSE"
                        retryable = False
                elif method in ("answerCallbackQuery", "editMessageText"):
                    value = result.get("result")
                    if value is not True and not (method == "editMessageText" and isinstance(value, dict)):
                        category = "INVALID_API_RESPONSE"
                        retryable = False
            except HTTPError:
                category = "HTTP_ERROR"
                if attempt_observer:
                    elapsed = (self._clock_ns() - start_ns) / 1_000_000
                    response_stamp = stamp(self._now())
            except (TimeoutError, URLError, OSError, HTTPException) as exc:
                reason = exc.reason if isinstance(exc, URLError) else exc
                category = "TIMEOUT" if isinstance(reason, TimeoutError) else "NETWORK_ERROR"
            except (json.JSONDecodeError, UnicodeError):
                category = "INVALID_API_RESPONSE"
            if attempt_observer:
                attempt_observer({
                    "attempt_number": attempt + 1, "request_start_timestamp_utc": request_start,
                    "response_timestamp_utc": response_stamp,
                    "api_response_time_ms": elapsed if elapsed is not None and elapsed >= 0 else None,
                    "telegram_message_id": message_id if category is None else None,
                    "outcome": "API_ACCEPTED" if category is None else "API_TIMEOUT" if category == "TIMEOUT" else "API_FAILED",
                    "error_category": category,
                })
            if category is None:
                return result
            last_category = category
            if not retryable:
                break
            if attempt < self._max_retries:
                self._sleep(min(30.0, 2.0**attempt))
        # No raw HTTP exception, URL, token, or arbitrary API description enters logs or tracebacks.
        reason = "message is not modified" if last_category == "MESSAGE_IS_NOT_MODIFIED" else last_category
        raise TelegramApiError(f"Telegram request {method} failed: {reason}") from None

    def get_updates(self, offset: int | None, timeout: int) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            payload["offset"] = offset
        return list(self._request("getUpdates", payload).get("result", []))

    def send_message(
        self,
        chat_id: str,
        text: str,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
        *, attempt_observer=None,
    ) -> None:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        self._request("sendMessage", payload, attempt_observer)

    def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
        *, attempt_observer=None,
    ) -> None:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": parse_mode,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        self._request("editMessageText", payload, attempt_observer)

    def answer_callback_query(self, callback_query_id: str, text: str | None = None, *, attempt_observer=None) -> None:
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text
        self._request("answerCallbackQuery", payload, attempt_observer)


def freshness_state(
    frame: pd.DataFrame,
    *,
    now: pd.Timestamp | None = None,
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
) -> tuple[str, float | None]:
    if frame.empty or "timestamp" not in frame:
        return "OFFLINE", None
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce").dropna()
    if timestamps.empty:
        return "OFFLINE", None
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    age = max(0.0, (current - timestamps.iloc[-1]).total_seconds())
    return ("LIVE" if age <= stale_after_seconds else "STALE"), age


def _html(value: Any) -> str:
    return escape("-" if value is None else str(value), quote=False)


def _value(row: pd.Series | None, name: str, digits: int = 2, *, current: bool = True) -> str:
    if row is None or not current:
        return "-"
    value = row.get(name)
    if value is None or pd.isna(value):
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return _html(value)


def _text(row: pd.Series | None, name: str, default: str = "-") -> str:
    if row is None:
        return default
    value = row.get(name)
    return default if value is None or pd.isna(value) else str(value)


def _is_true(row: pd.Series | None, name: str) -> bool:
    return _text(row, name, "false").strip().lower() == "true"


def _valid_current(state: str, row: pd.Series | None) -> bool:
    return state == "LIVE" and _is_true(row, "valid")


def _format_wib(value: Any) -> str:
    if value is None or pd.isna(value):
        return "-"
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return _html(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert(WIB).strftime("%d-%m-%Y %H:%M:%S WIB")


def _source(row: pd.Series | None) -> str:
    return _text(row, "source", "UNKNOWN")


def _freshness_badge(state: str) -> str:
    return {"LIVE": "🟢 LIVE", "STALE": "🟡 STALE", "OFFLINE": "⚪ OFFLINE"}.get(state, "⚪ OFFLINE")


def _if_badge(status: str) -> str:
    return {
        "NORMAL": "🟢 NORMAL",
        "ANOMALY": "🟠 ANOMALY",
        "NOT_TRAINED": "⚪ NOT_TRAINED",
        "MODEL_UNAVAILABLE": "⚪ MODEL_UNAVAILABLE",
        "NOT READY": "⚪ NOT READY",
    }.get(status, f"⚪ {_html(status)}")


def _safety_badge(status: str) -> str:
    return {
        "NORMAL": "🟢 NORMAL",
        "EARLY WARNING": "🟠 WASPADA",
        "THRESHOLD ALERT": "🔴 BAHAYA",
        "SENSOR ERROR": "🔴 SENSOR ERROR",
    }.get(status, f"⚪ {_html(status)}")


def _quality_badge(valid: bool, state: str) -> str:
    if valid:
        return "🟢 VALID"
    if state == "STALE":
        return "🟡 STALE DATA"
    return "🔴 INVALID"


def _keyboard() -> dict[str, Any]:
    return {
        "keyboard": [
            ["📊 Cek Status", "🔍 Deteksi Anomali"],
            ["💨 Gas CO", "🌿 Gas CO₂"],
            ["📋 Riwayat", "ℹ️ Bantuan"],
        ],
        "resize_keyboard": True,
        "is_persistent": True,
    }


def _refresh_keyboard() -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": "🔄 Perbarui Status", "callback_data": "refresh_status"}]]}


class NotificationManager:
    """Tracks transitions without replaying historical rows on startup."""

    def __init__(self, cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS, error_grace_seconds: float = DEFAULT_ERROR_GRACE_SECONDS):
        self.cooldown_seconds = cooldown_seconds
        self.error_grace_seconds = error_grace_seconds
        self._initialized = False
        self._last_row_key: str | None = None
        self._last_safety = "NORMAL"
        self._last_if_anomaly = False
        self._error_since: float | None = None
        self._error_notified = False
        self._last_sent: dict[str, float] = {}

    def _sendable(self, event: str, now: float, *, bypass_cooldown: bool = False) -> bool:
        previous = self._last_sent.get(event)
        if bypass_cooldown or previous is None or now - previous >= self.cooldown_seconds:
            self._last_sent[event] = now
            return True
        return False

    def observe(self, row: pd.Series, *, state: str, now: float, row_key: str, audit=None) -> list[tuple[str, str]]:
        safety = _text(row, "safety_status", "SENSOR ERROR")
        previous_safety = self._last_safety

        def record(event, outcome, reason=""):
            if audit is not None:
                if event == "ANOMALY":
                    audit(event, "ANOMALY" if self._last_if_anomaly else "NON_ANOMALY", "ANOMALY", outcome, reason)
                else:
                    audit(event, previous_safety, safety, outcome, reason)

        if row_key == self._last_row_key:
            record("OBSERVATION", "SUPPRESSED_DUPLICATE", "SAME_FEED_ROW")
            return []
        self._last_row_key = row_key
        if not self._initialized:
            self._initialized = True
            self._last_safety = safety
            self._last_if_anomaly = _is_true(row, "is_anomaly") or _text(row, "if_status") == "ANOMALY"
            if self._last_safety == "SENSOR ERROR":
                self._error_since = now
            record("OBSERVATION", "NOT_ELIGIBLE", "INITIAL_STATE")
            return []
        if state != "LIVE":
            record("OBSERVATION", "NOT_ELIGIBLE", "FEED_NOT_LIVE")
            return []

        messages: list[tuple[str, str]] = []
        considered = False

        def consider(event, *, bypass_cooldown=False):
            nonlocal considered
            considered = True
            if self._sendable(event, now, bypass_cooldown=bypass_cooldown):
                messages.append((event, TelegramService._event_message(event, row)))
                record(event, "ELIGIBLE")
                return True
            record(event, "SUPPRESSED_COOLDOWN", "COOLDOWN")
            return False

        if_anomaly = _is_true(row, "is_anomaly") or _text(row, "if_status") == "ANOMALY"
        if safety == "SENSOR ERROR":
            self._error_since = self._error_since if self._error_since is not None else now
        else:
            self._error_since = None
            self._error_notified = False

        if if_anomaly and not self._last_if_anomaly:
            consider("ANOMALY")
        if safety == "THRESHOLD ALERT" and self._last_safety != safety:
            consider("DANGER", bypass_cooldown=True)
        elif safety == "EARLY WARNING" and self._last_safety != safety:
            consider("WARNING")
        elif (
            safety == "SENSOR ERROR"
            and self._error_since is not None
            and now - self._error_since >= self.error_grace_seconds
            and not self._error_notified
        ):
            if consider("SENSOR_ERROR"):
                self._error_notified = True
        elif safety == "NORMAL" and (self._last_safety != "NORMAL" or self._last_if_anomaly) and not if_anomaly:
            consider("NORMAL")
        if not considered:
            grace = safety == "SENSOR ERROR" and not self._error_notified
            record("OBSERVATION", "NOT_ELIGIBLE", "SENSOR_ERROR_GRACE" if grace else "NO_TRANSITION")

        self._last_safety = safety
        self._last_if_anomaly = if_anomaly
        return messages


class TelegramService:
    """Command, callback, and notification service; never opens sensor devices."""

    def __init__(
        self,
        api: TelegramApi,
        allowed_chat_ids: Iterable[str | int],
        data_file: Path = DEFAULT_DATA_FILE,
        *,
        stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        error_grace_seconds: float = DEFAULT_ERROR_GRACE_SECONDS,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic_fn: Callable[[], float] = time.monotonic,
        notification_audit: NotificationAudit | None = None,
    ) -> None:
        self.api = api
        self.allowed_chat_ids = frozenset(str(item) for item in allowed_chat_ids)
        self.data_file = Path(data_file)
        self.stale_after_seconds = stale_after_seconds
        self.now_fn = now_fn
        self.monotonic_fn = monotonic_fn
        self.notifications = NotificationManager(cooldown_seconds, error_grace_seconds)
        self._offset: int | None = None
        self.notification_audit = notification_audit
        self._notification_contexts = {}

    def _frame(self) -> tuple[pd.DataFrame, str, float | None]:
        frame = read_sensor_feed(self.data_file)
        state, age = freshness_state(frame, now=pd.Timestamp(self.now_fn()), stale_after_seconds=self.stale_after_seconds)
        return frame, state, age

    @staticmethod
    def _status_html(row: pd.Series | None, state: str, age: float | None, valid: bool) -> str:
        freshness = _freshness_badge(state)
        age_text = f" ({age:.1f} detik)" if age is not None else ""
        if row is None:
            return (
                "<b>🚗 CABIN GAS MONITORING</b>\n"
                "━━━━━━━━━━━━━━━━━━━━\n"
                f"<b>🔌 Status koneksi sistem</b>\nFreshness: {freshness}{age_text}\n"
                "Belum ada data live."
            )
        current = valid
        if_status = _text(row, "if_status", "UNKNOWN") if current else "OFFLINE"
        model_status = _text(row, "model_status", "UNKNOWN")
        safety_status = _text(row, "safety_status", "UNKNOWN") if current else "SENSOR ERROR"
        mode = [f"Mode: <code>{BASELINE_MODE}</code>"] if _text(row, "monitoring_mode") == BASELINE_MODE else []
        return "\n".join([
            "<b>🏠 CABIN GAS MONITORING</b>",
            "━━━━━━━━━━━━━━━━━━━━",
            "<b>🔌 Status koneksi sistem</b>",
            f"Freshness: <b>{freshness}</b>{age_text}",
            f"Sumber data: <code>{_html(_source(row))}</code>",
            *mode,
            "",
            "<b>💨 Konsentrasi gas</b>",
            f"CO: <b>{_html(_value(row, 'co_ppm', current=current))} ppm</b>  |  MA: {_html(_value(row, 'co_ma', current=current))} ppm",
            f"CO₂: <b>{_html(_value(row, 'co2_ppm', 1, current=current))} ppm</b>  |  MA: {_html(_value(row, 'co2_ma', 1, current=current))} ppm",
            "",
            "<b>🌡️ Kondisi lingkungan</b>",
            f"Suhu: {_html(_value(row, 'temperature_c', 1, current=current))} °C  |  Kelembapan: {_html(_value(row, 'humidity_rh', 1, current=current))} %RH",
            "",
            "<b>🧠 Analisis sistem</b>",
            f"Isolation Forest: {_if_badge(if_status)}",
            f"Model: <code>{_html(model_status)}</code>",
            f"Anomaly score: <code>{_html(_value(row, 'anomaly_score', 4, current=current))}</code>",
            f"Safety status: {_safety_badge(safety_status)}",
            f"Kualitas sensor: {_quality_badge(valid, state)}",
            "",
            f"🕒 Pembacaan: <code>{_html(_format_wib(row.get('timestamp')))}</code>",
        ])

    def _latest_context(self) -> tuple[pd.Series | None, str, float | None, bool]:
        frame, state, age = self._frame()
        row = frame.iloc[-1] if not frame.empty else None
        return row, state, age, _valid_current(state, row)

    @staticmethod
    def _single_value_html(label: str, row: pd.Series | None, state: str, valid: bool, raw_name: str, ma_name: str) -> str:
        if row is None:
            return f"<b>📈 {label}</b>\nBelum ada data live."
        if not valid:
            return f"<b>📈 {label}</b>\nData terakhir berstatus <b>{_html(state)}</b> atau invalid; nilai tidak dianggap pembacaan terkini."
        return "\n".join([
            f"<b>📈 {label}</b>",
            f"Saat ini: <b>{_html(_value(row, raw_name))} ppm</b>",
            f"Moving Average: {_html(_value(row, ma_name))} ppm",
            f"Freshness: {_freshness_badge(state)}",
        ])

    def _history_html(self) -> str:
        frame, state, _ = self._frame()
        if frame.empty:
            return "<b>📋 Riwayat peringatan</b>\nBelum ada data."
        safety = frame.get("safety_status", pd.Series(index=frame.index, dtype=str)).astype(str)
        if_status = frame.get("if_status", pd.Series(index=frame.index, dtype=str)).astype(str)
        history = frame[safety.isin(["EARLY WARNING", "THRESHOLD ALERT", "SENSOR ERROR"]) | if_status.eq("ANOMALY")].tail(5).iloc[::-1]
        if history.empty:
            return f"<b>📋 Riwayat peringatan</b>\nTidak ada peringatan tercatat. Freshness: {_freshness_badge(state)}"
        lines = ["<b>📋 Riwayat peringatan (5 terakhir)</b>"]
        for _, row in history.iterrows():
            status = _text(row, "safety_status", _text(row, "if_status", "UNKNOWN"))
            lines.append(
                f"• {_html(_format_wib(row.get('timestamp')))} | {_safety_badge(status)} | "
                f"CO <b>{_html(_value(row, 'co_ppm'))}</b> ppm | CO₂ <b>{_html(_value(row, 'co2_ppm', 1))}</b> ppm"
            )
        return "\n".join(lines)

    def handle_command(self, chat_id: str | int, command: str) -> str | None:
        if str(chat_id) not in self.allowed_chat_ids:
            return None
        raw = command.strip()
        command_name = STATUS_BUTTONS.get(raw, raw.split()[0].split("@", 1)[0].lower() if raw else "/help")
        if command_name == "/start":
            return "<b>🏠 CABIN GAS MONITORING</b>\nBot monitoring CO dan CO₂ aktif.\nGunakan menu untuk memilih informasi."
        if command_name == "/help":
            return "<b>ℹ️ Bantuan</b>\n/status atau 📊 Cek Status\n/anomaly atau 🔍 Deteksi Anomali\n/co atau 💨 Gas CO\n/co2 atau 🌿 Gas CO₂\n/history atau 📋 Riwayat\n/help atau ℹ️ Bantuan"
        row, state, age, valid = self._latest_context()
        if command_name == "/status":
            return self._status_html(row, state, age, valid)
        if command_name == "/co":
            return self._single_value_html("Gas CO", row, state, valid, "co_ppm", "co_ma")
        if command_name == "/co2":
            return self._single_value_html("Gas CO₂", row, state, valid, "co2_ppm", "co2_ma")
        if command_name == "/anomaly":
            if row is None:
                return "<b>🔍 Deteksi Anomali</b>\nBelum ada data live."
            if not valid:
                return f"<b>🔍 Deteksi Anomali</b>\nFreshness: {_freshness_badge(state)}\nData tidak tersedia sebagai pembacaan terkini."
            return "\n".join([
                "<b>🔍 Deteksi Anomali</b>",
                f"Isolation Forest: {_if_badge(_text(row, 'if_status', 'UNKNOWN'))}",
                f"Model: <code>{_html(_text(row, 'model_status', 'UNKNOWN'))}</code>",
                f"Anomaly score: <code>{_html(_value(row, 'anomaly_score', 4))}</code>",
                f"Safety status: {_safety_badge(_text(row, 'safety_status', 'UNKNOWN'))}",
            ])
        if command_name == "/history":
            return self._history_html()
        return "Perintah tidak dikenali. Gunakan /help."

    def _send_response(self, chat_id: str, command: str, response: str) -> None:
        markup = _refresh_keyboard() if command in ("/status", "📊 Cek Status") else _keyboard()
        self._audited_request(self.api.send_message, (chat_id, response, markup, "HTML"), self._command_audit("REPLY"))

    def _command_audit(self, operation: str, *, denied: bool = False):
        if self.notification_audit is None:
            return None
        now = self.now_fn()
        context = self.notification_audit.context(None, None, now, channel="COMMAND", notification_type=operation)
        context.update(record_type="OPPORTUNITY", outcome="NOT_ELIGIBLE" if denied else "ELIGIBLE",
                       suppression_reason="UNAUTHORIZED" if denied else "",
                       eligibility_timestamp_utc=None if denied else stamp(now))
        self.notification_audit.append(context)
        return context

    def _audited_request(self, method, args: tuple, context):
        if context is None or not isinstance(self.api, TelegramBotClient):
            return method(*args)
        dispatch = uuid4().hex

        def record(attempt):
            self.notification_audit.append({**context, **attempt, "dispatch_id": dispatch, "record_type": "ATTEMPT"})

        return method(*args, attempt_observer=record)

    def handle_callback_query(self, callback_query: dict[str, Any]) -> bool:
        callback_id = callback_query.get("id")
        message = callback_query.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        if callback_id is None or chat_id is None or str(chat_id) not in self.allowed_chat_ids:
            self._command_audit("CALLBACK", denied=True)
            return False
        data = callback_query.get("data", "")
        self._audited_request(self.api.answer_callback_query, (str(callback_id), "Memperbarui status..."),
                              self._command_audit("CALLBACK"))
        if data != "refresh_status":
            return True
        row, state, age, valid = self._latest_context()
        try:
            self._audited_request(self.api.edit_message_text, (
                str(chat_id), int(message["message_id"]), self._status_html(row, state, age, valid),
                _refresh_keyboard(), "HTML",
            ), self._command_audit("EDIT"))
        except TelegramApiError as exc:
            if "message is not modified" not in str(exc).lower():
                raise
        return True

    def handle_update(self, update: dict[str, Any]) -> bool:
        if "callback_query" in update:
            return self.handle_callback_query(update["callback_query"])
        message = update.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        text = message.get("text")
        if chat_id is None or not isinstance(text, str):
            return False
        words = text.split(maxsplit=1)
        command = words[0].partition("@")[0].lower() if words else ""
        log_command = command in ("/start", "/status", "/co", "/co2")
        if str(chat_id) not in self.allowed_chat_ids:
            self._command_audit("REPLY", denied=True)
            if log_command:
                print(f"Telegram command rejected by chat allowlist: {command}")
            return False
        response = self.handle_command(chat_id, text)
        if response:
            self._send_response(str(chat_id), text, response)
            if log_command:
                print(f"Telegram command reply accepted by API: {command}")
        return True

    def poll_once(self, timeout: int = DEFAULT_POLL_TIMEOUT_SECONDS) -> int:
        updates = self.api.get_updates(self._offset, timeout)
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                self._offset = update_id + 1
            self.handle_update(update)
        return len(updates)

    def process_notifications(self) -> list[tuple[str, str]]:
        frame, state, _ = self._frame()
        self._notification_contexts = {}
        if frame.empty:
            return []
        row = frame.iloc[-1]
        row_key = f"{_text(row, 'timestamp')}|{_text(row, 'sample_id')}"
        observed = self.now_fn() if self.notification_audit is not None else None

        def record(event, previous, current, outcome, reason):
            context = self.notification_audit.context(row, frame.attrs.get("feed_path"), observed, notification_type=event)
            states = SAFETY_STATES + IF_STATES + ("NON_ANOMALY",)
            context.update(record_type="OPPORTUNITY", previous_status=previous if previous in states else "",
                           current_status=current if current in states else "",
                           outcome=outcome, suppression_reason=reason,
                           eligibility_timestamp_utc=stamp(self.now_fn()) if outcome == "ELIGIBLE" else None)
            self.notification_audit.append(context)
            if outcome == "ELIGIBLE":
                self._notification_contexts[event] = context

        return self.notifications.observe(row, state=state, now=self.monotonic_fn(), row_key=row_key,
                                          audit=record if self.notification_audit is not None else None)

    @staticmethod
    def _event_message(event: str, row: pd.Series) -> str:
        heading = {
            "ANOMALY": "<b>🔍 ANOMALI ISOLATION FOREST</b>",
            "WARNING": "<b>🟠 PERINGATAN WASPADA</b>",
            "DANGER": "<b>🔴 PERINGATAN BAHAYA</b>",
            "SENSOR_ERROR": "<b>🔴 GANGGUAN SENSOR</b>",
            "NORMAL": "<b>🟢 SISTEM KEMBALI NORMAL</b>",
        }.get(event, "<b>📡 NOTIFIKASI SISTEM</b>")
        return heading + "\n" + TelegramService._event_details(row, event)

    @staticmethod
    def _event_details(row: pd.Series, event: str) -> str:
        source = _source(row)
        safety = _text(row, "safety_status", "UNKNOWN")
        if_status = _text(row, "if_status", "UNKNOWN")
        valid = _is_true(row, "valid")
        return "\n".join([
            "━━━━━━━━━━━━━━━━━━━━",
            f"CO: <b>{_html(_value(row, 'co_ppm', current=valid))} ppm</b> | MA: {_html(_value(row, 'co_ma', current=valid))} ppm",
            f"CO₂: <b>{_html(_value(row, 'co2_ppm', 1, current=valid))} ppm</b> | MA: {_html(_value(row, 'co2_ma', 1, current=valid))} ppm",
            f"IF status: {_if_badge(if_status)}",
            f"Safety status: {_safety_badge(safety)}",
            f"Kualitas sensor: {_quality_badge(valid, 'LIVE' if valid else 'OFFLINE')}",
            f"Waktu kejadian: <code>{_html(_format_wib(row.get('timestamp')))}</code>",
            f"Sumber data: <code>{_html(source)}</code>",
        ])

    @staticmethod
    def _anomaly_message(row: pd.Series) -> str:
        return TelegramService._event_message("ANOMALY", row)

    @staticmethod
    def _warning_message(row: pd.Series) -> str:
        return TelegramService._event_message("WARNING", row)

    @staticmethod
    def _danger_message(row: pd.Series) -> str:
        return TelegramService._event_message("DANGER", row)

    @staticmethod
    def _sensor_error_message(row: pd.Series) -> str:
        return TelegramService._event_message("SENSOR_ERROR", row)

    @staticmethod
    def _normal_message(row: pd.Series) -> str:
        return TelegramService._event_message("NORMAL", row)

    def run_forever(
        self,
        *,
        poll_timeout: int = DEFAULT_POLL_TIMEOUT_SECONDS,
        stop_event=None,
        max_iterations: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        backoff = 1.0
        iterations = 0
        while stop_event is None or not stop_event.is_set():
            if max_iterations is not None and iterations >= max_iterations:
                return
            try:
                self.poll_once(poll_timeout)
                for event, message in self.process_notifications():
                    for chat_id in self.allowed_chat_ids:
                        self._audited_request(self.api.send_message, (chat_id, message, _keyboard(), "HTML"),
                                              self._notification_contexts.get(event))
                backoff = 1.0
            except TelegramApiError as exc:
                cause = exc.__cause__
                reason = f"HTTP {cause.code}" if isinstance(cause, HTTPError) else type(cause or exc).__name__
                print(f"Telegram connection unavailable; retrying in {backoff:.0f}s ({reason})")
                sleep_fn(backoff)
                backoff = min(30.0, backoff * 2.0)
            iterations += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram monitoring service for the gas CSV")
    parser.add_argument("--csv", type=Path, help="Override GAS_DATA_FILE")
    audit_mode = parser.add_mutually_exclusive_group()
    audit_mode.add_argument("--audit-trial", type=Path, help="Read this trial's samples.csv and record notification audit")
    audit_mode.add_argument("--notification-audit-dir", type=Path, help="Record ordinary feed audit without trial attribution")
    parser.add_argument("--clock-sync", choices=CLOCK_STATES, default="UNKNOWN")
    args = parser.parse_args()
    settings = TelegramSettings.from_environment()
    feed = args.csv or settings.data_file
    audit_dir = args.notification_audit_dir
    if args.audit_trial is not None:
        feed = args.audit_trial / "samples.csv"
        if args.csv is not None and args.csv.resolve() != feed.resolve():
            parser.error("--audit-trial requires this trial's samples.csv")
        audit_dir = args.audit_trial / AUDIT_DIR
    audit = NotificationAudit(audit_dir, trial_dir=args.audit_trial, clock_sync_status=args.clock_sync) if audit_dir else None
    service = TelegramService(
        TelegramBotClient(settings.token),
        settings.allowed_chat_ids,
        feed,
        stale_after_seconds=settings.stale_after_seconds,
        cooldown_seconds=settings.cooldown_seconds,
        error_grace_seconds=settings.error_grace_seconds,
        notification_audit=audit,
    )
    print(f"Telegram service started; CSV source: {feed}")
    try:
        if audit is None:
            service.run_forever(poll_timeout=settings.poll_timeout_seconds)
        else:
            stop = Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stop.set())
            with audit:
                service.run_forever(poll_timeout=settings.poll_timeout_seconds, stop_event=stop)
    except KeyboardInterrupt:
        print("Telegram service stopped safely.")


if __name__ == "__main__":
    main()
