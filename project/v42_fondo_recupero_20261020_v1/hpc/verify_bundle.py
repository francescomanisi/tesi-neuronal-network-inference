"""Verify the frozen recovery bundle before and inside Slurm."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify(bundle):
    bundle = Path(bundle).resolve()
    project = bundle / "project/v42_fondo_recupero_20261020_v1"
    problems = []
    manifest_path = project / "PROJECT_MANIFEST.json"
    if not manifest_path.is_file():
        return dict(status="failed", problems=["missing PROJECT_MANIFEST.json"])
    manifest = json.loads(manifest_path.read_text("utf-8"))
    for relative, expected in manifest.get("files", {}).items():
        path = project / relative
        if not path.is_file():
            problems.append("missing " + relative)
        elif digest(path) != expected:
            problems.append("hash mismatch " + relative)
    config = project / "config/CONFIG.json"
    calibration = project / "data/CALIBRATION.json"
    fresh = project / "data/FRESH_COHORT.json"
    if not config.is_file():
        problems.append("missing CONFIG.json")
    elif manifest.get("config_sha256") != digest(config):
        problems.append("config hash mismatch")
    if not calibration.is_file():
        problems.append("missing CALIBRATION.json")
    elif manifest.get("calibration_sha256") != digest(calibration):
        problems.append("calibration hash mismatch")
    if not fresh.is_file():
        problems.append("missing FRESH_COHORT.json")
    elif manifest.get("fresh_manifest_sha256") != digest(fresh):
        problems.append("fresh cohort hash mismatch")
    else:
        payload = json.loads(fresh.read_text("utf-8"))
        if len(payload.get("cases", [])) != 192:
            problems.append("fresh cohort is not 192 cases")
        for row in payload.get("cases", []):
            path = project / row["fixture"]
            if not path.is_file():
                problems.append("missing fixture " + row["fixture"])
            elif digest(path) != row["fixture_sha256"]:
                problems.append("fixture hash mismatch " + row["fixture"])
    for relative in ("hpc/main.py", "hpc/worker.py", "hpc/job.slurm",
                     "hpc/submit.sh", "frozen/LICENSE_AUTOMIND.txt",
                     "README.md", "SUBMIT.md"):
        if not (project / relative).is_file():
            problems.append("missing " + relative)
    return dict(
        status="ok" if not problems else "failed",
        bundle=str(bundle),
        manifest_sha256=digest(manifest_path),
        files_checked=len(manifest.get("files", {})),
        problems=problems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    args = parser.parse_args()
    result = verify(args.bundle)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

