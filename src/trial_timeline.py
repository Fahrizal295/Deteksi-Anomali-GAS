"""Scheduled cues and observational events for a supervised SENSOR trial."""
from __future__ import annotations

import csv
import json
import re
from datetime import timedelta
from pathlib import Path

from .provenance import utc_now

NS = 1_000_000_000
S2_PILOT_PHASES = (
    (0, "NORMAL", "Pertahankan kondisi normal. Belum ada perlakuan."),
    (30, "GRADUAL_INCREASE", "Mulai perlakuan CO2 yang sudah disetujui. Jangan mengejar threshold."),
    (150, "RECOVERY", "Hentikan perlakuan. Biarkan kondisi pulih sesuai protokol."),
)
SCHEDULED_EVENTS = ("TRIAL_START", "SCHEDULED_STIMULUS_START", "SCHEDULED_STIMULUS_STOP")
REPLACEMENT_S1_TRIALS = {"test_s1_002_r01": "test_s1_002"}


def trial_profile(trial_id, stimulus_start=None, recovery_start=None, *, mode="controlled"):
    """Resolve the fixed pilot or an explicitly planned active final trial."""
    if mode == "passive-vehicle-cabin":
        if trial_id not in ("test_s3_001", "test_s3_002", "test_s4_001"):
            raise ValueError("Passive cabin mode requires a reserved S3/S4 trial ID")
        if stimulus_start is not None or recovery_start is not None:
            raise ValueError("Passive observation has no stimulus or recovery schedule")
        return trial_id.split("_")[1].upper(), "TESTING", 300, (
            (0, "PASSIVE_OBSERVATION", "Observasi kabin EV kosong selama 300 detik. Operator tetap di luar; hanya perubahan ventilasi. Tanpa pelepasan gas atau pembakaran. Hentikan bila kondisi tidak aman."),
        )
    if mode != "controlled":
        raise ValueError("Unknown trial mode")
    if trial_id in ("pilot_s2_001", "pilot_s2_002"):
        if stimulus_start is not None or recovery_start is not None:
            raise ValueError("S2 pilot cue times are fixed at 30 and 150 seconds")
        return "S2", "PILOT", 180, S2_PILOT_PHASES
    if trial_id in REPLACEMENT_S1_TRIALS:
        if stimulus_start is not None or recovery_start is not None:
            raise ValueError("S1 is normal for the full replacement trial")
        return "S1", "TESTING", 300, S2_PILOT_PHASES[:1]
    if trial_id == "test_s3_001":
        if stimulus_start not in (None, 30) or recovery_start not in (None, 270):
            raise ValueError("Final S3 cue times are fixed at 30 and 270 seconds")
        return "S3", "TESTING", 300, (
            (0, "NORMAL", "Pertahankan kondisi normal. Belum ada perlakuan."),
            (30, "GRADUAL_INCREASE", "Personel fasilitas: ikuti SOP CO/CO2 yang disetujui; pantau monitor independen dan kriteria emergency stop. Jangan mengejar threshold."),
            (270, "RECOVERY", "Personel fasilitas: hentikan perlakuan dan lakukan recovery sesuai SOP fasilitas."),
        )
    match = re.fullmatch(r"test_s([12])_00[123]", trial_id)
    if not match:
        raise ValueError("Trial ID is not in the active pilot or final reservation set")
    if match[1] == "1":
        if stimulus_start is not None or recovery_start is not None:
            raise ValueError("S1 is normal for the full trial")
        return "S1", "TESTING", 300, S2_PILOT_PHASES[:1]
    if stimulus_start not in (None, 30) or recovery_start not in (None, 270):
        raise ValueError("Final S2 cue times are fixed at 30 and 270 seconds")
    phases = tuple((offset, phase, cue) for offset, (_, phase, cue) in zip(
        (0, 30, 270), S2_PILOT_PHASES))
    return "S2", "TESTING", 300, phases


class TrialTimeline:
    def __init__(self, trial, release_ns, clock_mapping, duration_s, phases, journal, emit):
        self.trial = trial
        self.release_ns = release_ns
        self.clock_ns, self.clock_utc = clock_mapping
        self.duration_s = duration_s
        self.phases = phases
        self.journal = journal
        self.emit = emit
        self.next_phase = 0
        self.last_tick = None
        self.ended = False

    def _publish(self, record):
        self.journal.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.journal.flush()
        self.emit(record)

    def update(self, now_ns):
        elapsed_ns = max(0, now_ns - self.release_ns)
        elapsed_s = min(self.duration_s, elapsed_ns // NS)
        while self.next_phase < len(self.phases) and elapsed_s >= self.phases[self.next_phase][0]:
            offset, phase, instruction = self.phases[self.next_phase]
            scheduled_ns = self.release_ns + offset * NS
            scheduled_utc = self.clock_utc + timedelta(microseconds=(scheduled_ns - self.clock_ns) / 1000)
            self._publish({
                "type": "SCHEDULE", "event": SCHEDULED_EVENTS[self.next_phase], "truth": "SCHEDULE_ONLY",
                "trial_id": self.trial, "phase": phase, "instruction": instruction, "elapsed_s": offset,
                "remaining_s": self.duration_s - offset,
                "scheduled_monotonic_ns": scheduled_ns, "scheduled_utc": scheduled_utc.isoformat(),
                "cue_issued_utc": utc_now(), "cue_delay_ms": (now_ns - scheduled_ns) / 1e6,
            })
            self.next_phase += 1
        if elapsed_s != self.last_tick:
            self.emit({"type": "PROGRESS", "trial_id": self.trial,
                       "phase": self.phases[max(0, self.next_phase - 1)][1], "elapsed_s": elapsed_s,
                       "remaining_s": self.duration_s - elapsed_s})
            self.last_tick = elapsed_s

    def finish(self, outcome):
        if not self.ended:
            self._publish({"type": "TRIAL_END", "trial_id": self.trial, "outcome": outcome, "recorded_utc": utc_now()})
            self.ended = True


def observed_events(rows, co_threshold, co2_threshold, scheduled_stimulus_ns, scheduled_stop_ns):
    """Extract observations from actual rows. None of these is independent ground truth."""
    events = []
    first = set()
    previous_safety = None
    previous_threshold = {"CO": None, "CO2": None}
    previous_if = None
    inference_at_cue = None
    for row in rows:
        timestamp = row["timestamp"]
        good = row["valid"] == "True"
        decision = int(row["decision_monotonic_ns"]) if row.get("decision_monotonic_ns") else None

        def add(name, clock_basis, **extra):
            events.append({
                "event": name, "measurement_utc": timestamp, "decision_utc": row.get("decision_timestamp", ""),
                "sample_index": row["sample_index"], "truth": "OBSERVATION_ONLY", "clock_basis": clock_basis, **extra,
            })
        if good and row["feature_ready"] == "True" and decision is not None:
            anomalous = row["if_prediction"] == "-1"
            if scheduled_stimulus_ns is not None and decision < scheduled_stimulus_ns:
                inference_at_cue = anomalous
            if anomalous and "FIRST_IF_ANOMALY" not in first:
                add("FIRST_IF_ANOMALY", "PIPELINE_DECISION")
                first.add("FIRST_IF_ANOMALY")
            if (scheduled_stimulus_ns is not None and scheduled_stimulus_ns <= decision < scheduled_stop_ns
                and anomalous and previous_if is False
                and "SCHEDULED_STIMULUS_RESPONSE" not in first):
                add("SCHEDULED_STIMULUS_RESPONSE", "POST_CUE_IF_TRANSITION",
                    response_s=(decision - scheduled_stimulus_ns) / NS)
                first.add("SCHEDULED_STIMULUS_RESPONSE")
            previous_if = anomalous
        else:
            previous_if = None
        if not good:
            previous_safety = None
            previous_threshold = {"CO": None, "CO2": None}
            continue
        safety = row["safety_status"]
        if safety == "EARLY WARNING" and "FIRST_EARLY_WARNING" not in first:
            add("FIRST_EARLY_WARNING", "PIPELINE_DECISION")
            first.add("FIRST_EARLY_WARNING")
        if safety == "THRESHOLD ALERT" and previous_safety != safety:
            add("THRESHOLD_ALERT", "PIPELINE_DECISION")
        if safety == "NORMAL" and previous_safety in ("EARLY WARNING", "THRESHOLD ALERT"):
            add("RETURN_TO_NORMAL", "PIPELINE_DECISION")
        previous_safety = safety
        for gas, field, threshold in (("CO", "co_ppm", co_threshold), ("CO2", "co2_ppm", co2_threshold)):
            over = float(row[field]) >= threshold
            if over and previous_threshold[gas] is False:
                add("RAW_SENSOR_THRESHOLD_CROSSING", "SENSOR_CYCLE_TIMESTAMP", gas=gas, threshold_ppm=threshold)
            elif over and previous_threshold[gas] is None:
                add("RAW_SENSOR_AT_OR_ABOVE_THRESHOLD", "SENSOR_CYCLE_TIMESTAMP", gas=gas, threshold_ppm=threshold)
            previous_threshold[gas] = over
    return events, inference_at_cue


def read_records(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
