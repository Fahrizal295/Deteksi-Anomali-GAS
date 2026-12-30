import hashlib
import json

import pytest

from src.scenario_correction import read_scenario_assignment, effective_scenario


def test_assignment_never_mutates_original_identity_and_fails_on_tampering(tmp_path):
    trial = tmp_path / "original_trial"
    trial.mkdir()
    manifest = {"trial_id": "original_trial", "scenario_id": "S3"}
    hashes = {}
    for name in ("manifest.json", "samples.csv", "cycle_timing.csv"):
        data = b"ISOLATED SOFTWARE FIXTURE"
        (trial / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    assert read_scenario_assignment(trial, manifest) is None
    assert effective_scenario(manifest) == "S3"
    folder = tmp_path / "scenario_corrections/original_trial"
    folder.mkdir(parents=True)
    record = {"schema_version": "scenario-correction-v1", "revision": 1, "original_trial_id": "original_trial",
              "original_scenario_id": "S3", "previous_correction_sha256": None, "corrected_scenario_id": "S4",
              "reason": "OPERATOR_REQUESTED_SCENARIO_CORRECTION", "original_artifact_sha256": hashes}
    path = folder / "correction.rev001.json"
    path.write_text(json.dumps(record))
    seal = path.with_suffix(".sha256")
    seal.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    corrected = {**manifest, "scenario_assignment": read_scenario_assignment(trial, manifest)}
    assert manifest["scenario_id"] == corrected["scenario_id"] == "S3"
    assert effective_scenario(corrected) == "S4"
    (trial / "samples.csv").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact mismatch"):
        read_scenario_assignment(trial, manifest)
    (trial / "samples.csv").write_bytes(b"ISOLATED SOFTWARE FIXTURE")
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_scenario_assignment(trial, manifest)
