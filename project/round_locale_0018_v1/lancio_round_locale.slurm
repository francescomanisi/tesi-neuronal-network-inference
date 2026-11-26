#!/usr/bin/env bash
# Job del round locale 0018: integrita' + unittest + dry-plan, poi run_locale.py.
# Argomenti: run code project source_plan reference_run prior prior_sha params
#            budget multiseed_run [audit_run] [extra]
set -uo pipefail
run="$1"
code="$2"
project="$3"
source_plan="$4"
reference_run="$5"
prior="$6"
prior_sha="$7"
params="$8"
budget="${9:-5}"
multiseed_run="${10:-}"
audit_run="${11:-}"
extra="${12:-}"
python_bin="${NSF_PYTHON:-python}"
child=""

preflight_failure() {
    local stage="$1"
    local message="$2"
    echo "PREREQUISITO FALLITO: $message" >&2
    "$python_bin" - "$run" "$stage" "$message" <<'PY' || true
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

run = Path(sys.argv[1])
stage = sys.argv[2]
message = sys.argv[3]
run.mkdir(parents=True, exist_ok=True)
utc = datetime.now(timezone.utc).isoformat()
payload = {"state": "failed_preflight", "failed_utc": utc, "stage": stage,
           "exit_code": 2, "message": message,
           "note": ("Nessuna simulazione eseguita: il job si e' fermato prima di "
                    "run_locale.py.")}
status_path = run / "run_status.json"
previous = None
if status_path.is_file():
    try:
        previous = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        previous = None
written = [run / "PREFLIGHT_FAILURE.txt"]
(run / "PREFLIGHT_FAILURE.txt").write_text(message + "\n", encoding="utf-8",
                                           newline="\n")
if isinstance(previous, dict) and previous.get("state") in (
        "completed_for_review", "finished", "partial_for_review"):
    side = run / ("preflight_failure_%s.json" % datetime.now(
        timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    side.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    written.append(side)
else:
    status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                           newline="\n")
    (run / "job_exit.json").write_text(json.dumps(
        {"exit_code": 2, "state": "failed_preflight", "incomplete": True,
         "utc": utc, "stage": stage}, indent=2) + "\n", encoding="utf-8",
        newline="\n")
    written += [status_path, run / "job_exit.json"]
archive = run / "round_locale0018_preflight_fallito.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for path in written:
        tar.add(path, arcname=str(run.name) + "/" + path.name)
print("Diagnostica di preflight (nessuna simulazione): " + str(archive))
PY
    exit 2
}

forward_signal() {
    local sig="$1"
    if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
        kill "-$sig" "$child" 2>/dev/null || true
        echo "SEGNALE $sig inoltrato al figlio Python (pid $child)" >&2
    else
        echo "SEGNALE $sig: nessun figlio Python attivo" >&2
    fi
}

trap 'echo "SEGNALE USR1: limite di tempo vicino" >&2; forward_signal USR1' USR1
trap 'echo "SEGNALE TERM: stop richiesto" >&2; forward_signal TERM' TERM
trap 'echo "SEGNALE INT: stop richiesto" >&2; forward_signal INT' INT

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "SLURM_JOB_ID assente: questo script gira solo dentro un job Slurm." >&2
    exit 2
fi
if ! source "$project/env_automind/bin/activate"; then
    echo "PREREQUISITO FALLITO: attivazione ambiente $project/env_automind" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$run/matplotlib_cache_locale0018"
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    echo "PREREQUISITO FALLITO: creazione MPLCONFIGDIR $MPLCONFIGDIR" >&2
    exit 2
fi
if ! "$python_bin" "$code/verifica_pacchetto.py" "$code"; then
    preflight_failure "verifica_pacchetto" "integrita' del pacchetto (SHA256/LF)"
fi
if ! "$python_bin" -m unittest discover -s "$code" -p 'test_*.py' -v; then
    preflight_failure "unittest" "test locali falliti, il round NON parte"
fi
if ! "$python_bin" "$code/dry_plan_locale.py" --source-plan "$source_plan" \
        --multiseed-run "$multiseed_run" --out "$run/dry_plan.json"; then
    preflight_failure "dry_plan" "selezione del centro 0018 / piano OAT non valida"
fi

args=(--run "$run" --source-plan "$source_plan" --reference-run "$reference_run" \
      --code-dir "$code" --prior "$prior" --prior-sha256 "$prior_sha" \
      --params "$params" --workers "${SLURM_CPUS_PER_TASK:-4}" \
      --per-sim-walltime 3000 --time-budget-hours "$budget" --resume)
if [ -n "$multiseed_run" ]; then
    args+=(--multiseed-run "$multiseed_run")
fi
if [ -n "$audit_run" ]; then
    args+=(--audit-run "$audit_run")
fi
if [ -n "$extra" ]; then
    args+=("$extra")
fi

"$python_bin" -u "$code/run_locale.py" "${args[@]}" &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done

"$python_bin" - "$code" "$run" "$rc" <<'PY' || true
import pathlib
import sys
sys.path.insert(0, sys.argv[1])
import run_state
run = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
status = run_state.read_status(run)
run_state.write_job_exit(run, rc, state=status.get("state"),
                         exit_file="job_exit_slurm.json",
                         extra={"slurm_reconciled": True, "slurm_job": True})
PY

echo "Exit code round locale 0018: $rc"
exit "$rc"
