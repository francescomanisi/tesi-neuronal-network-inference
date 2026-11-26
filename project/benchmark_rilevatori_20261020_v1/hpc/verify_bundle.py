"""Verify the frozen bundle before Slurm submission and again inside the job."""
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
    project = bundle / "project/benchmark_rilevatori_20261020_v1"
    problems = []
    manifest_path = project / "PROJECT_MANIFEST.json"
    if not manifest_path.is_file():
        return dict(status="failed", problems=["missing PROJECT_MANIFEST.json"],
                    bundle=str(bundle))
    manifest = json.loads(manifest_path.read_text("utf-8"))
    for relative, expected in manifest.get("files", {}).items():
        path = project / relative
        if not path.is_file():
            problems.append("missing " + relative)
        elif digest(path) != expected:
            problems.append("hash mismatch " + relative)
    config = project / "config/studio_config.json"
    thresholds_path = project / "config/HPC_THRESHOLDS.json"
    if not config.is_file():
        problems.append("missing studio config")
    elif manifest.get("config_sha256") != digest(config):
        problems.append("config hash mismatch")
    if not thresholds_path.is_file():
        problems.append("missing thresholds")
    else:
        thresholds = json.loads(thresholds_path.read_text("utf-8"))
        if thresholds.get("config_sha256") != manifest.get("config_sha256"):
            problems.append("thresholds/config mismatch")
        expected = {
            "poisson_baseline": 16.74731110491667,
            "poisson_broad": 329.91999472013845,
            "variance_hac": 9.938270125468742,
        }
        for key, value in expected.items():
            if float(thresholds.get(key, float("nan"))) != value:
                problems.append("cutoff changed " + key)
    case_manifest = project / "data/case_manifest.json"
    if not case_manifest.is_file():
        problems.append("missing case manifest")
    elif manifest.get("case_manifest_sha256") != digest(case_manifest):
        problems.append("case manifest hash mismatch")
    else:
        payload = json.loads(case_manifest.read_text("utf-8"))
        cases = payload.get("cases", [])
        if len(cases) != 192:
            problems.append("expected 192 synthetic cases, got %d" % len(cases))
        for row in cases:
            fixture = project / row["fixture"]
            if not fixture.is_file():
                problems.append("missing fixture " + row["fixture"])
            elif digest(fixture) != row["fixture_sha256"]:
                problems.append("fixture hash mismatch " + row["fixture"])
    for relative in ("hpc/pilot_main.py", "hpc/pilot_worker.py",
                     "hpc/job_pilot.slurm", "hpc/submit_pilot.sh",
                     "hpc/run_pilot.sh", "frozen/LICENSE_AUTOMIND.txt",
                     "SUBMIT.md"):
        if not (project / relative).is_file():
            problems.append("missing " + relative)
    return dict(
        status="ok" if not problems else "failed",
        bundle=str(bundle),
        manifest_sha256=digest(manifest_path) if manifest_path.is_file() else None,
        files_checked=len(manifest.get("files", {})),
        problems=problems,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    arguments = parser.parse_args()
    result = verify(arguments.bundle)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

