"""Snapshot nuovo e un solo job Slurm; nessun calcolo scientifico sul login node."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import json_safe
import report_vicini
from verifica_vicini import read, checked


def main():
    package = Path(__file__).resolve().parent
    spec = read(package/"PROTOCOLLO.json")
    root = Path(spec["base"])/"verifica_vicini_pilota"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_"), dir=root))
    (run/"code").mkdir()
    for path in package.iterdir():
        if path.is_file(): shutil.copyfile(path, run/"code"/path.name)
    (run/"plan.json").write_text(json.dumps(__import__('verifica_vicini').fallback_plan(spec), indent=2)+'\n')
    try:
        source = Path(spec["source_run"])
        checked(source/"cohort/selection.json", spec["pinned_source_metadata"]["cohort/selection.json"])
        job_file = source/"LAUNCH_JOB_ID.txt"
        active = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", "fmanisi"), "-o", "%A"],
                                check=True, capture_output=True, text=True).stdout.split()
        if job_file.is_file() and job_file.read_text().strip() in active:
            raise RuntimeError("Il job sorgente e ancora attivo")
        command = ["sbatch", "--parsable", "--partition=ulow", "--job-name=vicini_v42",
                   "--cpus-per-task=3", "--mem=24G", "--time=04:00:00",
                   "--signal=B:USR1@600", "--output="+str(run/"slurm_%j.out"),
                   "--error="+str(run/"slurm_%j.err"), str(run/"code/lancio_verifica.slurm"), str(run)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit(): raise RuntimeError("Risposta sbatch inattesa: "+result.stdout)
        (run/"LAUNCH_JOB_ID.txt").write_text(job_id+"\n", encoding="utf-8")
        (run/"LAUNCH_COMMAND.json").write_text(json.dumps(command, indent=2)+"\n", encoding="utf-8")
        print("Job avviato: "+job_id)
        print("Run: "+str(run))
        print("A fine job scarica: "+str(run/"report_verifica_vicini_pilota.tar.gz"))
        return 0
    except Exception as exc:
        json_safe.write_json(run/"run_status.json", {"state":"submission_failed", "exit_code":2,
                                                    "reason":type(exc).__name__+": "+str(exc)})
        report_vicini.generate(run, spec)
        report_vicini.archive(run)
        print("Avvio fallito: "+str(exc)+"; report: "+str(run), file=sys.stderr)
        return 2


if __name__ == "__main__": raise SystemExit(main())
