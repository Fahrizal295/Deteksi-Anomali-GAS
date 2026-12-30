"""Documentary S3 gate. This does not replace a facility safety interlock."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def verify_s3_safety(path, trial_id, *, now=None, mode="controlled"):
    """Validate trial-specific attestation and hash-pinned facility documents offline."""
    if path is None:
        raise ValueError("S3 requires --safety-record with facility-approved documentation")
    path = Path(path).resolve()
    payload = path.read_bytes()
    record = json.loads(payload)
    def need(ok, message):
        if not ok:
            raise ValueError("S3 safety blocked: " + message)
    def text(value):
        return isinstance(value, str) and bool(value.strip())
    def stamp(value):
        dt = datetime.fromisoformat(value)
        need(dt.tzinfo is not None, "timestamps require timezone")
        return dt
    now = now or datetime.now(timezone.utc)
    if mode == "passive-vehicle-cabin":
        need(record.get("schema_version") == "passive-cabin-safety-v1", "passive schema")
        need(record.get("trial_id") == trial_id and trial_id in ("test_s3_001", "test_s3_002", "test_s4_001"), "passive trial identity")
        need(record.get("mode") == mode, "passive mode identity")
        need(stamp(record["confirmed_at_utc"]) <= now < stamp(record["valid_until_utc"]), "expired or future attestation")
        for key in ("electric_vehicle", "no_combustion_engine", "no_intentional_gas_release", "ventilation_changes_only", "cabin_unoccupied", "sensors_inside_cabin", "operator_and_laptop_outside", "stop_on_unsafe_conditions", "applicable_interlocks_preserved", "operator_ready"):
            need(record.get(key) is True, key)
        return {"record": record, "record_path": str(path), "record_sha256": hashlib.sha256(payload).hexdigest(),
                "documents": {}, "verification_scope": "PASSIVE_CABIN_OPERATOR_ATTESTATION_ONLY"}
    need(mode == "controlled", "unknown mode")
    need(record.get("schema_version") == "s3-safety-v1", "schema")
    need(record.get("trial_id") == trial_id, "trial identity")
    for key in ("facility_id", "sop_id", "sop_revision", "approved_by", "supervisor_name", "supervisor_qualification", "operator_name", "emergency_stop_criteria", "emergency_shutdown_procedure"):
        need(text(record.get(key)), key)
    need(stamp(record["confirmed_at_utc"]) <= now < stamp(record["valid_until_utc"]), "expired or future attestation")
    for key in ("controlled_facility_operational", "calibrated_source_operational", "ventilation_exhaust_operational", "independent_co_monitor_operational", "emergency_shutdown_operational", "qualified_supervision_present", "facility_approval_confirmed", "exposure_limits_satisfied", "operator_ready"):
        need(record.get(key) is True, key)
    for key in ("source_calibration_id", "independent_co_monitor_id", "monitor_calibration_id"):
        need(text(record.get(key)), key)
    limits = record.get("facility_exposure_limits")
    need(isinstance(limits, list) and bool(limits), "facility exposure limits missing")
    for limit in limits:
        need(isinstance(limit, dict), "limit format")
        need(text(limit.get("name")) and text(limit.get("units")) and text(limit.get("averaging_period")) and text(limit.get("sop_reference")), "limit identity and SOP reference")
        value = limit.get("value")
        need(type(value) in (int, float) and math.isfinite(value) and value > 0, "limit value")
    need(any(x.get("gas") == "CO" for x in limits), "CO exposure limit missing")
    documents = record.get("documents", {})
    evidence = {}
    for role in ("approved_sop", "facility_approval", "source_calibration", "monitor_calibration"):
        doc = documents.get(role, {})
        need(text(doc.get("path")) and text(doc.get("sha256")), "missing document: " + role)
        file = (path.parent / doc["path"]).resolve()
        data = file.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        need(bool(data) and digest == doc["sha256"], "document integrity: " + role)
        evidence[role] = {"path": str(file), "sha256": digest}
    return {"record": record, "record_path": str(path), "record_sha256": hashlib.sha256(payload).hexdigest(),
            "documents": evidence, "verification_scope": "DOCUMENT_INTEGRITY_AND_OPERATOR_ATTESTATION_ONLY"}


def snapshot_s3_safety(evidence, stage):
    """Preserve verified input bytes and documents without revising operator evidence."""
    folder = Path(stage) / "safety"
    folder.mkdir(exist_ok=False)
    payload = Path(evidence["record_path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != evidence["record_sha256"]:
        raise ValueError("S3 safety record changed before handoff")
    (folder / "operator_safety_record.json").write_bytes(payload)
    for role, doc in evidence["documents"].items():
        data = Path(doc["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != doc["sha256"]:
            raise ValueError("S3 safety document changed before handoff")
        (folder / role).write_bytes(data)
    (folder / "verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
