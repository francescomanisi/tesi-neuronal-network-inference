#!/usr/bin/env bash
# Job del round mirato v1: integrita' + unittest, poi run_round.py (nessun training).
# Exit code di run_round.py (0 ok, 3 parziale, 2 errore), riconciliato e registrato.
# Argomenti: run, code, project, reference_run, prior, prior_sha, params, budget,
#            [extra] opzionale (es. --recover-stale-lock)
set -uo pipefail
run="$1"
code="$2"
project="$3"
reference_run="$4"
prior="$5"
prior_sha="$6"
params="$7"
budget="${8:-21}"
extra="${9:-}"
python_bin="${NSF_PYTHON:-python}"
child=""

preflight_failure() {
    # Diagnostica durabile per un preflight fallito: il job si ferma PRIMA di
    # run_round.py, quindi nessuna simulazione e' stata eseguita e il run NON
    # contiene un dataset. Usa solo la stdlib: deve funzionare anche se la copia
    # del pacchetto e' corrompita.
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
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
payload = {
    "state": "failed_preflight",
    "failed_utc": utc,
    "stage": stage,
    "message": message,
    "note": ("Nessuna simulazione e' stata eseguita: il job si e' fermato prima di "
             "run_round.py, quindi il dataset NON e' stato prodotto."),
    "counts": None,
    "figures": None,
}
previous = None
status_path = run / "run_status.json"
if status_path.is_file():
    try:
        previous = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        previous = None
written = [run / "PREFLIGHT_FAILURE.txt"]
(run / "PREFLIGHT_FAILURE.txt").write_text(message + "\n", encoding="utf-8",
                                           newline="\n")
if isinstance(previous, dict) and previous.get("state") == "finished":
    # Non sovrascrivere lo stato di un run gia' completato: si registra a parte.
    side = run / ("preflight_failure_%s.json" % stamp)
    side.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    written.append(side)
else:
    status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                           newline="\n")
    (run / "job_exit.json").write_text(
        json.dumps({"exit_code": 2, "state": "failed_preflight", "incomplete": True,
                    "utc": utc, "stage": stage}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    written += [status_path, run / "job_exit.json"]
archive = run / "round_mirato_preflight_fallito.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for path in written:
        tar.add(path, arcname=str(run.name) + "/" + path.name)
print("Diagnostica di preflight (nessuna simulazione eseguita): " + str(archive))
PY
    exit 2
}

forward_signal() {
    local sig="$1"
    if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
        # Slurm manda il segnale al guscio del job: senza inoltro il figlio Python
        # non scriverebbe la richiesta di stop e il pool non drenerebbe.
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
export MPLCONFIGDIR="$run/matplotlib_cache_round"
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

"$python_bin" -u "$code/run_round.py" --run "$run" --reference-run "$reference_run" \
  --code-dir "$code" --prior "$prior" --prior-sha256 "$prior_sha" --params "$params" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --per-sim-walltime 3000 \
  --time-budget-hours "$budget" --resume $extra &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done

# Riconciliazione durabile: un run incompleto non puo' uscire con 0.
"$python_bin" - "$code" "$run" "$rc" <<'PY' || true
import pathlib
import sys
sys.path.insert(0, sys.argv[1])
import run_state
run = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
status = run_state.read_status(run)
state = status.get("state")
run_state.write_job_exit(run, rc, state=state, exit_file="job_exit_slurm.json",
                         extra={"slurm_reconciled": True, "slurm_job": True})
PY

echo "Exit code round mirato: $rc"
exit "$rc"
