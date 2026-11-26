#!/usr/bin/env bash
# Job del round mirato 1B: integrita' + import + unittest, poi run_audit_1b.py.
# Nessuna simulazione e nessun training: solo lettura delle tracce salvate.
# Argomenti: out, code, project, round_run, reference_run, deadline, [prior_summary]
set -uo pipefail
out="$1"
code="$2"
project="$3"
round_run="$4"
reference_run="$5"
deadline="${6:-90}"
prior="${7:-}"
python_bin="${NSF_PYTHON:-python}"
child=""

preflight_failure() {
    # Diagnostica durabile per un preflight fallito: il job si ferma PRIMA di
    # run_audit_1b.py, quindi nessuna traccia e' stata analizzata. Usa solo la
    # stdlib: deve funzionare anche se la copia del pacchetto e' corrompita.
    local stage="$1"
    local message="$2"
    echo "PREREQUISITO FALLITO: $message" >&2
    "$python_bin" - "$out" "$stage" "$message" <<'PY' || true
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

out = Path(sys.argv[1])
stage = sys.argv[2]
message = sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
utc = datetime.now(timezone.utc).isoformat()
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
payload = {
    "state": "failed_preflight",
    "failed_utc": utc,
    "stage": stage,
    "exit_code": 2,
    "partial": True,
    "message": message,
    "note": ("Nessuna traccia e' stata analizzata: il job si e' fermato prima di "
             "run_audit_1b.py. Le tracce originali restano intatte."),
}
previous = None
status_path = out / "audit_status.json"
if status_path.is_file():
    try:
        previous = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        previous = None
written = []
(out / "PREFLIGHT_FAILURE.txt").write_text(message + "\n", encoding="utf-8",
                                           newline="\n")
written.append(out / "PREFLIGHT_FAILURE.txt")
if isinstance(previous, dict) and previous.get("state") == "completed_for_review":
    side = out / ("preflight_failure_%s.json" % stamp)
    side.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    written.append(side)
else:
    status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                           newline="\n")
    (out / "job_exit.json").write_text(
        json.dumps({"exit_code": 2, "state": "failed_preflight", "incomplete": True,
                    "utc": utc, "stage": stage}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    written += [status_path, out / "job_exit.json"]
archive = out / "round_mirato_1b_preflight_fallito.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for path in written:
        tar.add(path, arcname=str(out.name) + "/" + path.name)
print("Diagnostica di preflight (nessuna traccia analizzata): " + str(archive))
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
export MPLCONFIGDIR="$out/matplotlib_cache_audit1b"
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    echo "PREREQUISITO FALLITO: creazione MPLCONFIGDIR $MPLCONFIGDIR" >&2
    exit 2
fi
if ! "$python_bin" "$code/verifica_pacchetto.py" "$code"; then
    preflight_failure "verifica_pacchetto" "integrita' del pacchetto (SHA256/LF)"
fi
if ! "$python_bin" -m unittest discover -s "$code" -p 'test_*.py' -v; then
    preflight_failure "unittest" "test locali falliti, l'audit NON parte"
fi

if [ -n "$prior" ]; then
    "$python_bin" -u "$code/run_audit_1b.py" --round-run "$round_run" \
      --reference-run "$reference_run" --output "$out" \
      --deadline-minutes "$deadline" --prior-summary "$prior" &
else
    "$python_bin" -u "$code/run_audit_1b.py" --round-run "$round_run" \
      --reference-run "$reference_run" --output "$out" \
      --deadline-minutes "$deadline" &
fi
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done

# Riconciliazione durabile: un audit incompleto non puo' uscire con 0.
"$python_bin" - "$code" "$out" "$rc" <<'PY' || true
import pathlib
import sys
sys.path.insert(0, sys.argv[1])
import run_state
out = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
status = run_state.read_status(out)
run_state.write_job_exit(out, rc, state=status.get("state"),
                         exit_file="job_exit_slurm.json",
                         extra={"slurm_reconciled": True, "slurm_job": True})
PY

echo "Exit code audit 1B: $rc"
exit "$rc"
