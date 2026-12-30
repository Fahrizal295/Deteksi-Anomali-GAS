"""Isolated document fixtures only; no hardware, network or model fitting."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from src.trial_safety import verify_s3_safety, snapshot_s3_safety
from src.trial_timeline import trial_profile

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


@pytest.fixture
def record(tmp_path):
    doc = tmp_path / "fixture.txt"
    doc.write_bytes(b"UNIT TEST DOCUMENT ONLY - NOT A FACILITY APPROVAL")
    data = {"schema_version": "s3-safety-v1", "trial_id": "test_s3_001",
            "confirmed_at_utc": "2026-12-11T00:00:00+00:00", "valid_until_utc": "2026-12-13T00:00:00+00:00"}
    for key in ("facility_id", "sop_id", "sop_revision", "approved_by", "supervisor_name", "supervisor_qualification", "operator_name", "emergency_stop_criteria", "emergency_shutdown_procedure", "source_calibration_id", "independent_co_monitor_id", "monitor_calibration_id"):
        data[key] = "TEST FIXTURE ONLY"
    for key in ("controlled_facility_operational", "calibrated_source_operational", "ventilation_exhaust_operational", "independent_co_monitor_operational", "emergency_shutdown_operational", "qualified_supervision_present", "facility_approval_confirmed", "exposure_limits_satisfied", "operator_ready"):
        data[key] = True
    # Unit-test value is arbitrary and must never be treated as an exposure recommendation.
    data["facility_exposure_limits"] = [{"gas": "CO", "name": "fixture", "value": 1, "units": "fixture units", "averaging_period": "fixture", "sop_reference": "fixture"}]
    data["documents"] = {role: {"path": "fixture.txt", "sha256": hashlib.sha256(doc.read_bytes()).hexdigest()} for role in ("approved_sop", "facility_approval", "source_calibration", "monitor_calibration")}
    path = tmp_path / "safety.json"
    path.write_text(json.dumps(data))
    return path, data


def test_s3_schedule_and_no_unreserved_trials():
    p = trial_profile("test_s3_001")
    assert p[:3] == ("S3", "TESTING", 300)
    assert [x[0] for x in p[3]] == [0, 30, 270]
    for trial in ("test_s3_002", "test_s4_001"):
        with pytest.raises(ValueError):
            trial_profile(trial)
    with pytest.raises(ValueError):
        trial_profile("test_s3_001", 30, 240)


def test_document_snapshot_is_byte_identical(record, tmp_path):
    path, _ = record
    evidence = verify_s3_safety(path, "test_s3_001", now=NOW)
    snapshot_s3_safety(evidence, tmp_path)
    assert (tmp_path / "safety/operator_safety_record.json").read_bytes() == path.read_bytes()
    assert (tmp_path / "safety/approved_sop").read_bytes() == (tmp_path / "fixture.txt").read_bytes()


@pytest.mark.parametrize("key", ["sop_id", "emergency_stop_criteria", "supervisor_qualification", "facility_exposure_limits", "documents", "independent_co_monitor_operational", "ventilation_exhaust_operational", "emergency_shutdown_operational", "calibrated_source_operational", "qualified_supervision_present", "exposure_limits_satisfied"])
def test_missing_requirement_blocks(record, key):
    path, data = record
    data.pop(key)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_s3_safety(path, "test_s3_001", now=NOW)


def test_expiry_identity_and_tampering(record):
    path, _ = record
    with pytest.raises(ValueError):
        verify_s3_safety(path, "test_s3_002", now=NOW)
    with pytest.raises(ValueError):
        verify_s3_safety(path, "test_s3_001", now=datetime(2027, 1, 1, tzinfo=timezone.utc))
    path.with_name("fixture.txt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_s3_safety(path, "test_s3_001", now=NOW)


def test_controller_plan_and_fail_closed_before_hardware(tmp_path):
    base = [sys.executable, "-m", "src.semi_automated_trial", str(tmp_path), "--trial-id", "test_s3_001"]
    plan = subprocess.run(base + ["--plan-only"], capture_output=True, text=True, timeout=30)
    assert plan.returncode == 0, plan.stderr
    assert json.loads(plan.stdout)["safety_documentation_required"] is True
    for flags in ([], ["--precheck-only"], ["--operator-ready", "--final-approved"]):
        result = subprocess.run(base + flags, capture_output=True, text=True, timeout=30)
        assert result.returncode != 0
        assert "requires --safety-record" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.fixture
def passive_record(tmp_path):
    data={"schema_version":"passive-cabin-safety-v1", "trial_id":"test_s3_001", "mode":"passive-vehicle-cabin",
          "confirmed_at_utc":"2026-12-11T00:00:00+00:00", "valid_until_utc":"2026-12-13T00:00:00+00:00"}
    for key in ("electric_vehicle", "no_combustion_engine", "no_intentional_gas_release", "ventilation_changes_only", "cabin_unoccupied", "sensors_inside_cabin", "operator_and_laptop_outside", "stop_on_unsafe_conditions", "applicable_interlocks_preserved", "operator_ready"):
        data[key]=True
    path=tmp_path/"passive.json"
    path.write_text(json.dumps(data))
    return path,data


def test_passive_plan_does_not_schedule_stimulation():
    for trial in ("test_s3_001","test_s3_002","test_s4_001"):
        profile=trial_profile(trial,mode="passive-vehicle-cabin")
        assert profile[2]==300
        assert [p[1] for p in profile[3]]==["PASSIVE_OBSERVATION"]
    with pytest.raises(ValueError):
        trial_profile("test_s3_001",30,270,mode="passive-vehicle-cabin")


def test_passive_attestation_cannot_authorize_controlled_exposure(passive_record):
    path,_=passive_record
    assert verify_s3_safety(path,"test_s3_001",now=NOW,mode="passive-vehicle-cabin")["documents"]=={}
    with pytest.raises(ValueError):
        verify_s3_safety(path,"test_s3_001",now=NOW)


def test_second_passive_trial_identity_is_explicit(passive_record):
    path,data=passive_record
    with pytest.raises(ValueError):
        verify_s3_safety(path,"test_s3_002",now=NOW,mode="passive-vehicle-cabin")
    data["trial_id"]="test_s3_002"
    path.write_text(json.dumps(data))
    assert verify_s3_safety(path,"test_s3_002",now=NOW,mode="passive-vehicle-cabin")["record"]["trial_id"]=="test_s3_002"
    with pytest.raises(ValueError):
        trial_profile("test_s3_003",mode="passive-vehicle-cabin")


@pytest.mark.parametrize("key",["electric_vehicle","no_combustion_engine","no_intentional_gas_release","ventilation_changes_only","cabin_unoccupied","sensors_inside_cabin","operator_and_laptop_outside","stop_on_unsafe_conditions","applicable_interlocks_preserved","operator_ready"])
def test_passive_missing_confirmation_blocks(passive_record,key):
    path,data=passive_record
    data.pop(key)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_s3_safety(path,"test_s3_001",now=NOW,mode="passive-vehicle-cabin")


def test_passive_controller_plan_and_execution_gate(tmp_path):
    base=[sys.executable,"-m","src.semi_automated_trial",str(tmp_path),"--trial-id","test_s3_001","--observation-mode","passive-vehicle-cabin"]
    result=subprocess.run(base+["--plan-only"],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    plan=json.loads(result.stdout)
    assert plan["operator_safety_record_required"] and not plan["safety_documentation_required"]
    assert len(plan["phases"])==1 and plan["acquisition_started"] is False
    result=subprocess.run(base+["--operator-ready","--final-approved"],capture_output=True,text=True,timeout=30)
    assert result.returncode!=0 and "requires --safety-record" in result.stderr
    assert not list(tmp_path.iterdir())
