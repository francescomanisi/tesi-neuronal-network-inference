"""Verify frozen bundle sources and HPC thresholds before submitting Slurm."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    arguments = parser.parse_args()
    bundle = Path(arguments.bundle).resolve()
    project = bundle / "project" / "studio_rumore_burst_v1"
    output = bundle / "outputs" / "studio_rumore_burst_v1"
    manifest_path = output / "SOURCE_MANIFEST.json"
    thresholds_path = output / "HPC_THRESHOLDS.json"
    problems = []
    if not manifest_path.is_file():
        problems.append("missing SOURCE_MANIFEST.json")
        manifest = {}
    else:
        manifest = json.loads(manifest_path.read_text("utf-8"))
    config = project / "config.json"
    if not config.is_file():
        problems.append("missing config.json")
    elif manifest.get("config_sha256") != digest(config):
        problems.append("config hash mismatch")
    for relative, expected in manifest.get("code_sha256", {}).items():
        path = project / relative
        if not path.is_file():
            problems.append("missing code file " + relative)
        elif digest(path) != expected:
            problems.append("code hash mismatch " + relative)
    if not thresholds_path.is_file():
        problems.append("missing HPC_THRESHOLDS.json")
    else:
        thresholds = json.loads(thresholds_path.read_text("utf-8"))
        if thresholds.get("config_sha256") != manifest.get("config_sha256"):
            problems.append("thresholds/config hash mismatch")
        for key in ("poisson_baseline", "poisson_broad", "variance_hac"):
            if not isinstance(thresholds.get(key), (int, float)):
                problems.append("missing numeric threshold " + key)
    for relative in ("hpc/replay_a11.py", "hpc/job_a11.slurm"):
        if not (project / relative).is_file():
            problems.append("missing " + relative)
    result = {
        "status": "ok" if not problems else "failed",
        "bundle": str(bundle),
        "problems": problems,
    }
    print(json.dumps(result, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
