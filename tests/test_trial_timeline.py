import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.trial_timeline import NS, S2_PILOT_PHASES, TrialTimeline, observed_events, read_records, trial_profile


def test_s2_cues_at_scheduled_boundaries_and_no_duplicate_markers():
    anchor = 500 * NS
    journal = io.StringIO()
    output = []
    mapping = (anchor, datetime(2026, 12, 11, tzinfo=timezone.utc))
    control = TrialTimeline("pilot_s2_001", anchor, mapping, 180, S2_PILOT_PHASES, journal, output.append)
    for second in (0, 0, 29, 30, 30, 149, 150, 179, 180):
        control.update(anchor + second * NS)
    control.finish("COMPLETED")
    control.finish("COMPLETED")
    entries = [json.loads(line) for line in journal.getvalue().splitlines()]
    assert [row["elapsed_s"] for row in entries[:-1]] == [0, 30, 150]
    assert all(row["truth"] == "SCHEDULE_ONLY" for row in entries[:-1])
    assert entries[-1]["outcome"] == "COMPLETED"
    assert output[-2]["remaining_s"] == 0


def test_emergency_finish_does_not_publish_future_cues():
    journal = io.StringIO()
    mapping = (0, datetime(2026, 12, 11, tzinfo=timezone.utc))
    control = TrialTimeline("pilot_s2_001", 0, mapping, 180, S2_PILOT_PHASES, journal, lambda _: None)
    control.update(0)
    control.finish("INTERRUPTED")
    events = [json.loads(line) for line in journal.getvalue().splitlines()]
    assert [event["type"] for event in events] == ["SCHEDULE", "TRIAL_END"]
    assert events[-1]["outcome"] == "INTERRUPTED"


def test_automatic_events_from_existing_sealed_s1_do_not_create_ground_truth():
    trial = Path("data/reports/phase_11_1/pilot_s1_001")
    if not trial.is_dir():
        pytest.skip("Local sealed SENSOR S1 archive unavailable")
    timing = read_records(trial / "cycle_timing.csv")
    anchor = int(timing[0]["scheduled_release_monotonic_ns"])
    rows = read_records(trial / "samples.csv")
    events, _ = observed_events(rows, 35, 1000, anchor + 30 * NS, anchor + 150 * NS)
    assert {"FIRST_IF_ANOMALY", "FIRST_EARLY_WARNING"} <= {event["event"] for event in events}
    assert all(event["truth"] == "OBSERVATION_ONLY" for event in events)
    assert not any("ground_truth" in event or "anomaly_onset" in event for event in events)


def test_final_profiles_use_300_slots_without_unapproved_cues():
    assert trial_profile("test_s1_001")[:3] == ("S1", "TESTING", 300)
    assert len(trial_profile("test_s1_001")[3]) == 1
    assert [phase[0] for phase in trial_profile("test_s2_001")[3]] == [0, 30, 270]
    with pytest.raises(ValueError):
        trial_profile("test_s2_001", 30, 240)
    with pytest.raises(ValueError):
        trial_profile("test_s3_gradual_001", 30, 240)
    assert [phase[0] for phase in trial_profile("test_s2_001", 30, 270)[3]] == [0, 30, 270]


def test_approved_s1_replacement_profile_is_normal_and_300_seconds():
    profile = trial_profile("test_s1_002_r01")
    assert profile[:3] == ("S1", "TESTING", 300)
    assert len(profile[3]) == 1
    assert [phase[1] for phase in profile[3]] == ["NORMAL"]
    with pytest.raises(ValueError):
        trial_profile("test_s1_002_r02")
