"""Record operator observations separately from raw samples and verified labels."""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import timedelta, timezone
from pathlib import Path
from uuid import uuid4

from .experiment_logging import DEFAULT_EXPERIMENTS_DIR, validate_trial_id
from .provenance import explicit_utc, read_json, sha256_file, utc_now, verify_sha256, write_new_json


KINDS = (
    "trial-start", "normal-confirmation", "stimulus-start", "independent-onset",
    "reference-crossing", "stimulus-stop", "recovery-confirmation", "device-receipt", "trial-end",
)
SOURCES = ("OPERATOR_OBSERVATION", "INDEPENDENT_REFERENCE", "INDEPENDENT_DEVICE")
WIB = timezone(timedelta(hours=7))
MENU = (
    ("Normal confirmation", "normal-confirmation", "Operator mengonfirmasi kondisi normal."),
    ("Stimulus start", "stimulus-start", "Operator mencatat stimulus mulai."),
    ("Independent anomaly onset", "independent-onset", "Onset dicatat berdasarkan bukti referensi."),
    ("Reference threshold crossing", "reference-crossing", "Crossing dicatat berdasarkan bukti referensi."),
    ("Telegram device receipt", "device-receipt", "Penerimaan dicatat berdasarkan bukti perangkat."),
    ("Stimulus stop", "stimulus-stop", "Operator mencatat stimulus berhenti."),
    ("Recovery confirmation", "recovery-confirmation", "Operator mengonfirmasi recovery."),
)


def save_marker(a, *, recorded=None):
    validate_trial_id(a.trial_id)
    validate_trial_id(a.event_id)
    if not a.notes or not a.notes.strip():
        raise ValueError("Operator notes are required")
    if a.kind in ("independent-onset", "reference-crossing") and (
        a.source != "INDEPENDENT_REFERENCE" or not a.evidence or not a.evidence.strip() or not a.observed_at
    ):
        raise ValueError("Independent reference observations require source, evidence and explicit timestamp")
    if a.kind == "device-receipt" and (
        a.source != "INDEPENDENT_DEVICE" or not a.evidence or not a.evidence.strip()
        or not all((a.notification_id, a.dispatch_id, a.telegram_message_id))
        or a.uncertainty_ms is None or not math.isfinite(a.uncertainty_ms) or a.uncertainty_ms < 0
    ):
        raise ValueError("Device receipts require independent evidence, dispatch identity and time uncertainty")
    directory = a.directory / a.trial_id
    if a.supersedes:
        if not re.fullmatch(r"[0-9a-f]{32}", a.supersedes):
            raise ValueError("Invalid superseded marker ID")
        previous = directory / (a.supersedes + ".json")
        verify_sha256(previous, previous.with_suffix(".sha256").read_text(encoding="ascii").strip())
        entry = read_json(previous)
        if (entry["trial_id"], entry["event_id"], entry["kind"]) != (a.trial_id, a.event_id, a.kind):
            raise ValueError("Revision must refer to the same trial, event and marker kind")
    recorded = recorded or utc_now()
    observed = explicit_utc(a.observed_at or recorded)
    marker_id = uuid4().hex
    record = {
        "schema_version": "1.0", "marker_id": marker_id, "trial_id": a.trial_id, "event_id": a.event_id,
        "kind": a.kind, "observed_at_utc": observed.isoformat(), "recorded_at_utc": recorded,
        "observed_at_wib": observed.astimezone(WIB).isoformat(),
        "timestamp_source": "EXTERNAL_EVIDENCE" if a.observed_at else "OPERATOR_RECORDING_CLOCK",
        "label_source": a.source, "ground_truth_status": "UNVERIFIED", "evidence_reference": a.evidence,
        "notes": a.notes.strip(), "supersedes": a.supersedes, "clock_sync_status": a.clock_sync,
    }
    if a.kind == "device-receipt":
        record["receipt"] = {
            "notification_id": a.notification_id, "dispatch_id": a.dispatch_id,
            "telegram_message_id": a.telegram_message_id, "timestamp_uncertainty_ms": a.uncertainty_ms,
        }
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (marker_id + ".json")
    write_new_json(target, record)
    with target.with_suffix(".sha256").open("x", encoding="ascii") as checksum:
        checksum.write(sha256_file(target) + "\n")
    return {
        "path": str(target), "marker_id": marker_id, "observed_at_utc": record["observed_at_utc"],
        "observed_at_wib": record["observed_at_wib"], "ground_truth_status": "UNVERIFIED",
    }


def trial_elapsed(args, timestamp, *, cap_at_end=False):
    path = args.experiments_dir / args.trial_id / "manifest.json"
    try:
        manifest = read_json(path)
        if manifest.get("trial_id") != args.trial_id:
            return "N/A (identitas manifest berbeda)"
        start = explicit_utc(manifest["start_timestamp_utc"])
        observed = explicit_utc(timestamp)
        if cap_at_end and manifest.get("end_timestamp_utc"):
            observed = min(observed, explicit_utc(manifest["end_timestamp_utc"]))
    except FileNotFoundError:
        return "N/A (trial belum dimulai)"
    except (OSError, ValueError, KeyError):
        return "N/A (waktu mulai belum dapat dibaca)"
    return f"{(observed - start).total_seconds():+.3f} s"


def show_history(args):
    markers = []
    for path in (args.directory / args.trial_id).glob("*.json"):
        try:
            verify_sha256(path, path.with_suffix(".sha256").read_text(encoding="ascii").strip())
            marker = read_json(path)
            if marker["trial_id"] != args.trial_id or marker["marker_id"] != path.stem:
                raise ValueError("identitas marker berbeda")
            markers.append((explicit_utc(marker["observed_at_utc"]), marker))
        except (OSError, ValueError, KeyError):
            print(f"Dilewati, segel atau identitas belum terverifikasi: {path.name}")
    if not markers:
        print("Belum ada marker tersegel.")
    for _, marker in sorted(markers, key=lambda item: (item[0], item[1]["marker_id"])):
        elapsed = trial_elapsed(args, marker["observed_at_utc"])
        print(f'{marker["observed_at_wib"]} | {marker["observed_at_utc"]} | {elapsed} | '
              f'{marker["event_id"]} | {marker["kind"]} | {marker["label_source"]} | {marker["marker_id"]}')
        print(f'  {marker["notes"]}')
        if marker.get("evidence_reference"):
            print(f'  Bukti: {marker["evidence_reference"]}')


def interactive_menu(args):
    args.event_id = args.event_id or "operator_event"
    validate_trial_id(args.trial_id)
    validate_trial_id(args.event_id)
    while True:
        print(f"\nTrial {args.trial_id} · event {args.event_id} · elapsed {trial_elapsed(args, utc_now(), cap_at_end=True)}")
        for index, (label, _, _) in enumerate(MENU, start=1):
            print(f"{index}. {label}")
        print("8. View event history\n9. Exit")
        try:
            choice = input("Pilihan: ").strip()
            recorded = utc_now()
            if choice == "9":
                return
            if choice == "8":
                show_history(args)
                continue
            if choice not in ("1", "2", "3", "4", "5", "6", "7"):
                print("Masukkan angka 1–9.")
                continue
            _, kind, notes = MENU[int(choice) - 1]
            marker = argparse.Namespace(**vars(args))
            marker.kind = kind
            marker.notes = notes
            if kind in ("independent-onset", "reference-crossing"):
                marker.source = "INDEPENDENT_REFERENCE"
                marker.evidence = input("Sumber dan ID bukti referensi independen: ").strip()
                marker.observed_at = input("Waktu pada bukti (ISO 8601 dengan zona waktu): ").strip()
            elif kind == "device-receipt":
                marker.source = "INDEPENDENT_DEVICE"
                marker.evidence = input("Sumber dan ID bukti penerimaan perangkat: ").strip()
                marker.notification_id = input("Notification ID: ").strip()
                marker.dispatch_id = input("Dispatch ID: ").strip()
                marker.telegram_message_id = input("Telegram message ID: ").strip()
                marker.uncertainty_ms = float(input("Ketidakpastian timestamp (ms): ").strip())
                marker.observed_at = input("Waktu pada bukti (Enter untuk waktu pilihan menu): ").strip() or None
            saved = save_marker(marker, recorded=recorded)
            elapsed = trial_elapsed(args, saved["observed_at_utc"])
            print(f'Tersimpan {kind} | UTC {saved["observed_at_utc"]} | WIB {saved["observed_at_wib"]} '
                  f'| elapsed {elapsed} | ID {saved["marker_id"]} | UNVERIFIED')
        except (EOFError, KeyboardInterrupt):
            print("\nMenu ditutup.")
            return
        except (OSError, ValueError) as exc:
            print(f"Marker tidak tersimpan: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_id")
    parser.add_argument("event_id", nargs="?")
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("--menu", action="store_true", help="Open the interactive operator menu")
    parser.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR,
                        help="Read trial start time from this root")
    parser.add_argument("--source", choices=SOURCES, default=SOURCES[0])
    parser.add_argument("--directory", type=Path, default=Path("data/operator-markers"))
    parser.add_argument("--observed-at", help="Explicit timestamp from independent evidence; otherwise use capture UTC")
    parser.add_argument("--evidence", help="Stable evidence reference, without credentials")
    parser.add_argument("--notes")
    parser.add_argument("--supersedes", help="Exact ID of a prior sealed marker in this trial")
    parser.add_argument("--notification-id")
    parser.add_argument("--dispatch-id")
    parser.add_argument("--telegram-message-id")
    parser.add_argument("--uncertainty-ms", type=float)
    parser.add_argument("--clock-sync", choices=("UNKNOWN", "SYNCHRONIZED", "UNSYNCHRONIZED"), default="UNKNOWN")
    a = parser.parse_args()
    if a.menu and a.kind:
        parser.error("Choose the event kind from the interactive menu")
    if not a.menu and (not a.event_id or not a.kind or not a.notes):
        parser.error("event_id, kind and --notes are required outside the menu")
    try:
        if a.menu:
            interactive_menu(a)
        else:
            print(json.dumps(save_marker(a)))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
