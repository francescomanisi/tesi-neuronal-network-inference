#!/usr/bin/env bash
# Corpo del job: un solo sbatch, 8 CPU, 48 GB, 12 h (scadenza software 11.5 h).
#
# Ciclo di vita:
# - ogni prerequisito e fail-fast: id job, attivazione ambiente, MPLCONFIGDIR,
#   verifica SHA256/LF del pacchetto, test locali (che qui, con lo stack
#   scientifico presente, non vengono saltati);
# - il pipeline gira in una subshell che scrive il SUO codice di uscita reale in
#   `pipeline_rc.txt`: il finalizzatore usa quel codice e non l'artefatto del wait;
# - USR1 (segnale di anticipo Slurm, 30 minuti prima) viene inoltrato al pipeline,
#   che non avvia fasi nuove e chiude lo stadio figlio attivo; TERM/INT idem;
# - un exit code non zero non viene mai riscritto a 0.
set -uo pipefail
run="$1"
base="$2"
project="$3"
nsf_run="$4"
options="$5"
params="$6"
prior="$7"
prior_sha="$8"
b_run="${9:-}"
rc_file="$run/pipeline_rc.txt"
child=0
python_bin="${PILOTA_PYTHON:-python}"

finalize() {
    rc=$?
    trap - EXIT
    trap '' USR1 TERM INT
    set +e
    if [ -s "$rc_file" ]; then
        IFS= read -r staged_rc < "$rc_file"
        case "$staged_rc" in
            ''|*[!0-9]*) : ;;
            *) rc="$staged_rc" ;;
        esac
    fi
    if [ "$rc" -eq 75 ]; then exit 75; fi
    "$python_bin" -u "$run/code/finalize_run.py" "$run" "$rc"
    exit $?
}

fail_prereq() {
    reason="$1"
    code="${2:-2}"
    echo "PREREQUISITO FALLITO: $reason" >&2
    set +e
    if [ -f "$run/code/finalize_run.py" ]; then
        "$python_bin" -u "$run/code/finalize_run.py" --fail "$reason" \
            --exit-code "$code" "$run"
    fi
    exit "$code"
}

on_advance() {
    set +e
    "$python_bin" -u "$run/code/finalize_run.py" --signal USR1 "$run"
    [ "$child" -ne 0 ] && kill -USR1 "$child" 2>/dev/null
}

on_terminate() {
    set +e
    "$python_bin" -u "$run/code/finalize_run.py" --signal TERM "$run"
    [ "$child" -ne 0 ] && kill -TERM "$child" 2>/dev/null
}

trap finalize EXIT
trap on_advance USR1
trap on_terminate TERM INT

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "SLURM_JOB_ID assente: questo script gira solo dentro un job Slurm." >&2
    exit 2
fi
if ! source "$project/env_automind/bin/activate"; then
    fail_prereq "attivazione ambiente fallita: $project/env_automind/bin/activate" 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR" || fail_prereq "creazione MPLCONFIGDIR fallita" 2

python_bin="${PILOTA_PYTHON:-$(command -v python)}"
[ -x "$python_bin" ] || fail_prereq "interprete python non trovato" 2

if ! "$python_bin" "$run/code/verifica_pacchetto.py" "$run/code"; then
    fail_prereq "verifica integrita del pacchetto fallita (SHA256/LF)" 2
fi
if ! "$python_bin" -m unittest discover -s "$run/code" -p 'test_*.py' -v; then
    fail_prereq "test del pacchetto falliti: il pilota NON parte" 2
fi

: > "$rc_file"
(
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -USR1 "$pipeline_pid" 2>/dev/null; fi' USR1
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -TERM "$pipeline_pid" 2>/dev/null; fi' TERM
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -INT "$pipeline_pid" 2>/dev/null; fi' INT
    extra=()
    if [ -n "$b_run" ]; then
        extra+=(--b-run "$b_run")
    fi
    "$python_bin" -u "$run/code/run_pipeline_pilota.py" \
      --output "$run" --base "$base" --nsf-run "$nsf_run" ${extra[@]+"${extra[@]}"} \
      --mk1-options "$params" --nsf-options "$options" \
      --prior "$prior" --prior-sha256 "$prior_sha" \
      --n-cohort 1024 --n-reuse 320 --sample-count 1000 --max-proposals 1000000 \
      --batch-size 128 --learning-rate 5e-4 --max-epochs 300 --patience 30 \
      --eval-chunk 512 --threads 8 \
      --workers "${SLURM_CPUS_PER_TASK:-8}" --per-sim-walltime 3600 \
      --selftest-walltime 1800 --selftest-epochs 1 --min-training-seconds 2400 \
      --report-reserve 900 &
    pipeline_pid=$!
    pipeline_rc=0
    while true; do
        wait "$pipeline_pid"
        pipeline_rc=$?
        kill -0 "$pipeline_pid" 2>/dev/null || break
    done
    echo "$pipeline_rc" > "$rc_file"
    exit "$pipeline_rc"
) &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$rc"
