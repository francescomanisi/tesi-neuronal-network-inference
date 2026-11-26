#!/usr/bin/env bash
# Job di calcolo. Nessuna installazione, nessun download, nessun overwrite del
# posterior ufficiale.
#
# Ciclo di vita (v2):
# - OGNI prerequisito e controllato con fail-fast: id job, attivazione ambiente,
#   directory di lavoro, verifica hash/LF del pacchetto, test locali. Un
#   prerequisito fallito NON avvia il pipeline e lascia uno stato durabile.
# - il pipeline gira dentro una subshell che scrive il suo codice di uscita reale
#   in `pipeline_rc.txt`: il finalizzatore usa quel codice invece dell'artefatto
#   che il `wait` interrotto dai trap puo restituire. Un exit NON zero non viene
#   mai riscritto a 0.
# - USR1 (segnale di anticipo Slurm) viene inoltrato al pipeline, che ferma lo
#   stadio figlio attivo e chiude con stato terminale nonzero; TERM/INT vengono
#   inoltrati allo stesso modo.
set -uo pipefail
run="$1"
base="$2"
project="$3"
prior="$4"
prior_sha="$5"
rc_file="$run/pipeline_rc.txt"
child=0
# Interprete: dopo `source` dell'ambiente e' "python"; l'override esplicito serve
# per ambienti in cui il launcher vuole fissarlo e per i test di ciclo di vita.
python_bin="${POSTERIOR_PYTHON:-python}"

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
        "$python_bin" -u "$run/code/finalize_run.py" --fail "$reason" --exit-code "$code" "$run"
    fi
    exit "$code"
}

on_advance() {
    set +e
    "$python_bin" -u "$run/code/finalize_run.py" --signal USR1 "$run"
    if [ "$child" -ne 0 ]; then
        kill -USR1 "$child" 2>/dev/null
    fi
}

on_terminate() {
    set +e
    "$python_bin" -u "$run/code/finalize_run.py" --signal TERM "$run"
    if [ "$child" -ne 0 ]; then
        kill -TERM "$child" 2>/dev/null
    fi
}

trap finalize EXIT
trap on_advance USR1
trap on_terminate TERM INT

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "SLURM_JOB_ID assente: questo script gira solo dentro un job Slurm." >&2
    if [ -n "${run:-}" ] && [ -d "$run/code" ]; then
        "$python_bin" -u "$run/code/finalize_run.py" --fail "SLURM_JOB_ID assente" \
            --exit-code 2 "$run"
    fi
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
    fail_prereq "verifica integrita del pacchetto fallita (SHA256/LF): il pipeline NON parte" 2
fi
if ! "$python_bin" -m unittest discover -s "$run/code" -p 'test_*.py' -v; then
    fail_prereq "test locali falliti: il pipeline NON parte" 2
fi

: > "$rc_file"
(
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -USR1 "$pipeline_pid" 2>/dev/null; fi' USR1
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -TERM "$pipeline_pid" 2>/dev/null; fi' TERM
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -INT "$pipeline_pid" 2>/dev/null; fi' INT
    "$python_bin" -u "$run/code/run_pipeline.py" --base "$base" --output "$run" \
      --prior "$prior" --prior-sha256 "$prior_sha" \
      --chunk-epochs 20 --max-rounds 10 --early-stopping-patience 3 \
      --validation-fraction 0.15 --batch-size 256 --sample-count 2000 \
      --score-chunk 4096 --proper-subset 0 --threads 2 --device cpu \
      --density-estimator maf \
      --selftest-walltime 300 --export-walltime 600 --report-reserve 900 \
      --stage-min-seconds 60 &
    pipeline_pid=$!
    pipeline_rc=0
    while true; do
        wait "$pipeline_pid"
        pipeline_rc=$?
        if kill -0 "$pipeline_pid" 2>/dev/null; then
            continue
        fi
        break
    done
    echo "$pipeline_rc" > "$rc_file"
    exit "$pipeline_rc"
) &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    if kill -0 "$child" 2>/dev/null; then
        continue
    fi
    break
done
exit "$rc"
