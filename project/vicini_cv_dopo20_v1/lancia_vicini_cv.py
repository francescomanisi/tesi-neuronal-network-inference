"""Nuova cartella di run e un solo job Slurm; sul login node solo controlli di hash."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import json_safe
import report_cv
from vicini_cv import checked, fallback_plan, read


def sbatch_command(spec, run):
    r = spec["resources"]
    return ["sbatch", "--parsable", "--partition=" + r["partition"], "--job-name=" + spec["job_name"],
            "--cpus-per-task=%d" % r["cpus"], "--mem=" + r["mem"], "--time=" + r["time"],
            "--signal=" + r["signal"], "--output=" + str(run / "slurm_%j.out"),
            "--error=" + str(run / "slurm_%j.err"), str(run / "code/lancio_vicini_cv.slurm"), str(run)]


def main():
    package = Path(__file__).resolve().parent
    spec = read(package / "PROTOCOLLO.json")
    root = Path(spec["base"]) / spec["run_parent"]
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_"), dir=root))
    (run / "code").mkdir()
    for path in package.iterdir():
        if path.is_file():
            shutil.copyfile(path, run / "code" / path.name)
    json_safe.write_json(run / "plan.json", fallback_plan(spec))
    try:
        for name in ("prior", "mk1_options"):
            checked(spec["inputs"][name]["path"], spec["inputs"][name]["sha256"])
        for c in spec["circuits"]:
            for key in ("raw", "params", "source_identity"):
                checked(c[key]["path"], c[key]["sha256"])
        command = sbatch_command(spec, run)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            raise RuntimeError("Risposta sbatch inattesa: " + result.stdout)
        (run / "LAUNCH_JOB_ID.txt").write_text(job_id + "\n", encoding="utf-8")
        (run / "LAUNCH_COMMAND.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
        print("Job avviato: " + job_id)
        print("Run: " + str(run))
        print("A fine job scaricare: " + str(run / spec["archive_name"]))
        return 0
    except Exception as exc:
        json_safe.write_json(run / "run_status.json", {"state": "submission_failed", "exit_code": 2,
                                                      "reason": type(exc).__name__ + ": " + str(exc)})
        try:
            report_cv.generate(run, spec)
        finally:
            report_cv.archive(run, spec)
        print("Avvio fallito: " + str(exc) + "; report: " + str(run / spec["archive_name"]), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
