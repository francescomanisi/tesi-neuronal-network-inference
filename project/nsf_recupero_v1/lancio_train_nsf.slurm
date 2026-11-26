#!/usr/bin/env bash
# Fase 1. Nessuna installazione, nessun download, nessuna scrittura sull'ufficiale.
#
# Ciclo di vita (stesso schema verificato nel pacchetto morfologico v4):
# - ogni prerequisito e fail-fast: id job, attivazione ambiente, MPLCONFIGDIR,
#   verifica SHA256/LF del pacchetto, test locali;
# - il pipeline gira in una subshell che scrive il SUO codice di uscita reale in
#   `pipeline_rc.txt`: il finalizzatore usa quel codice e non l'artefatto del wait;
# - USR1 (segnale di anticipo Slurm) viene inoltrato al pipeline, che chiude lo
#   stadio figlio attivo e termina con stato terminale nonzero; TERM/INT idem;
# - un exit code non zero non viene mai riscritto a 0.
set -uo pipefail
run="$1"
base="$2"
project="$3"
prior="$4"
prior_sha="$5"
posterior="$6"
posterior_sha="$7"
params="$8"
reference="$9"
rc_file="$run/pipeline_rc.txt"
child=0
python_bin="${NSF_PYTHON:-python}"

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
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    fail_prereq "creazione MPLCONFIGDIR fallita: $MPLCONFIGDIR" 2
fi
if ! "$python_bin" "$run/code/verifica_pacchetto.py" "$run/code"; then
    fail_prereq "verifica integrita del pacchetto fallita (SHA256/LF)" 2
fi
if ! "$python_bin" -m unittest discover -s "$run/code" -p 'test_*.py' -v; then
    fail_prereq "test locali falliti: il pipeline NON parte" 2
fi

: > "$rc_file"
(
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -USR1 "$pipeline_pid" 2>/dev/null; fi' USR1
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -TERM "$pipeline_pid" 2>/dev/null; fi' TERM
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -INT "$pipeline_pid" 2>/dev/null; fi' INT
    "$python_bin" -u "$run/code/run_pipeline_fase1.py" --base "$base" --output "$run" \
      --prior "$prior" --prior-sha256 "$prior_sha" \
      --official-posterior "$posterior" --official-posterior-sha256 "$posterior_sha" \
      --params "$params" --reference "$reference" \
      --seed 2026093001 --draw-seed 2026093002 --analysis-seed 2026093003 \
      --sample-count 20 --batch-size 256 --learning-rate 5e-4 \
      --max-epochs 200 --patience 30 --snapshot-every 5 --threads 8 --score-chunk 4096 \
      --selftest-seed 2026093001 --selftest-epochs 2 --selftest-patience 2 \
      --selftest-walltime 900 --export-walltime 900 \
      --report-reserve 900 --stage-min-seconds 60 &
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
