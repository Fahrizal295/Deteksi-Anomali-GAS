"""Shared helpers for immutable research artifacts and provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return record


def write_new_json(path: Path, record: dict) -> None:
    content = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def has_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_sha256(path: Path, expected: object) -> str:
    if not has_sha256(expected):
        raise ValueError(f"Missing or invalid SHA-256 for {path.name}")
    if not path.is_file():
        raise ValueError(f"Missing file for SHA-256 verification: {path.name}")
    if sha256_file(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return expected


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


OUTPUT_PROVENANCE = "evaluation.provenance.json"
EVALUATOR_VERSIONS = {"classification": "1.1", "performance": "1.3", "report": "1.5", "baseline-report": "1.0",
                      "telegram": "1.0"}


def _output_hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): sha256_file(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path != folder / OUTPUT_PROVENANCE
    }


def seal_evaluation(folder: Path, kind: str, configuration: dict, inputs: dict, **references) -> Path:
    """Write the output seal last, after every report file has been closed."""
    path = folder / OUTPUT_PROVENANCE
    write_new_json(path, {
        "provenance_schema_version": "1.0", "evaluator": kind, "evaluator_version": EVALUATOR_VERSIONS[kind],
        "evaluation_timestamp_utc": utc_now(), "configuration": configuration, "trials": inputs,
        "upstream": references, "files": _output_hashes(folder),
    })
    return path


def verify_evaluation(folder: Path, kind: str) -> dict:
    path = folder / OUTPUT_PROVENANCE
    if not path.is_file():
        raise ValueError(f"Missing evaluation checksum provenance: {path}")
    record = read_json(path)
    if (
        record.get("provenance_schema_version") != "1.0"
        or record.get("evaluator") != kind or record.get("evaluator_version") != EVALUATOR_VERSIONS[kind]
        or not isinstance(record.get("configuration"), dict) or not isinstance(record.get("trials"), dict)
        or not isinstance(record.get("upstream"), dict)
    ):
        raise ValueError(f"Incompatible evaluation provenance: {path}")
    stamp = record.get("evaluation_timestamp_utc")
    if not isinstance(stamp, str):
        raise ValueError(f"Missing evaluation timestamp: {path}")
    explicit_utc(stamp)
    actual = _output_hashes(folder)
    if record.get("files") != actual:
        raise ValueError(f"Evaluation output SHA-256 mismatch or missing/extra files in {folder}")
    return record


def explicit_utc(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Timestamp requires an explicit UTC offset")
    return stamp.astimezone(timezone.utc)


def git_metadata() -> tuple[str | None, bool | None]:
    repo = Path(__file__).resolve().parents[1]
    options = dict(cwd=repo, capture_output=True, text=True, check=True, timeout=5)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], **options).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, None
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], **options).stdout
    except (OSError, subprocess.SubprocessError):
        return revision, None
    return revision, bool(dirty.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the SHA-256 inventory of evaluation outputs.")
    parser.add_argument("kind", choices=EVALUATOR_VERSIONS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify_evaluation(args.folder, args.kind), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
