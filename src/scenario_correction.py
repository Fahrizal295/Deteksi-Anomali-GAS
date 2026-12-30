"""External scenario assignments; sealed measurement identity remains immutable."""
import hashlib
import json
from pathlib import Path


def effective_scenario(manifest):
    return manifest.get("scenario_assignment", {}).get("corrected_scenario_id", manifest["scenario_id"])


def read_scenario_assignment(trial_dir, manifest):
    folder = Path(trial_dir).parent / "scenario_corrections" / manifest["trial_id"]
    records = sorted(folder.glob("correction.rev*.json"))
    if not records:
        return None
    previous = None
    for revision, path in enumerate(records, 1):
        if path.name != f"correction.rev{revision:03}.json":
            raise ValueError("Scenario correction revision gap")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if path.with_suffix(".sha256").read_text().split()[0] != digest:
            raise ValueError("Scenario correction checksum mismatch")
        record = json.loads(payload)
        if (record.get("schema_version"), record.get("revision"), record.get("original_trial_id"),
            record.get("original_scenario_id"), record.get("previous_correction_sha256")) != (
                "scenario-correction-v1", revision, manifest["trial_id"], manifest["scenario_id"], previous):
            raise ValueError("Scenario correction identity or chain mismatch")
        if record.get("corrected_scenario_id") not in ("S1", "S2", "S3", "S4") or not record.get("reason"):
            raise ValueError("Invalid scenario correction assignment")
        artifacts = record.get("original_artifact_sha256", {})
        if not {"manifest.json", "samples.csv", "cycle_timing.csv"} <= artifacts.keys():
            raise ValueError("Scenario correction lacks original provenance")
        for name, expected in artifacts.items():
            file = (Path(trial_dir) / name).resolve()
            if not file.is_relative_to(Path(trial_dir).resolve()) or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError("Corrected trial original artifact mismatch")
        previous = digest
    return {**record, "correction_sha256": digest}
