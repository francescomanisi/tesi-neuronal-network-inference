"""Nuova cartella di run e un solo job Slurm; sul login node solo controlli di hash."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import json_safe
import report_v43
from rimisura import check_code, checked, fallback_plan, read


def sbatch_command(spec, run):
    r = spec["resources"]
    return ["sbatch", "--parsable", "--partition=" + r["partition"], "--job-name=" + spec["job_name"],
            "--cpus-per-task=%d" % r["cpus"], "--mem=" + r["mem"], "--time=" + r["time"],
            "--signal=" + r["signal"], "--output=" + str(run / "slurm_%j.out"),
            "--error=" + str(run / "slurm_%j.err"), str(run / "code/lancio_rimisura.slurm"), str(run)]


def submit_checks(spec, package):
    """Codice congelato, opzioni MK1, raw della fase 1 (SHA256) e presenza dei raw della fase 2."""
    out = {"code": check_code(spec)}
    options = spec["inputs"]["mk1_options"]
    out["mk1_options"] = checked(options["path"], options["sha256"])
    for t in spec["phase1"]["tasks"]:
        if t["kind"] != "real":
            checked(t["raw"]["path"], t["raw"]["sha256"])
    rows = read(package / spec["phase2"]["rows_file"])
    absent = [r["task"] for r in rows if not r["missing"] and not Path(r["raw"]["path"]).is_file()]
    out["phase2_raw_absent"] = absent
    return out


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
        checks = submit_checks(spec, run / "code")
        json_safe.write_json(run / "submit_checks.json", checks)
        if checks["phase2_raw_absent"]:
            print("Attenzione: %d raw della fase 2 assenti (saranno guasti tecnici): %s" % (
                len(checks["phase2_raw_absent"]), ", ".join(checks["phase2_raw_absent"][:10])), file=sys.stderr)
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
            report_v43.generate(run, spec)
        finally:
            report_v43.archive(run, spec)
        print("Avvio fallito: " + str(exc) + "; report: " + str(run / spec["archive_name"]), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
