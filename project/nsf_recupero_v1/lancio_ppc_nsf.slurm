#!/usr/bin/env bash
# Fase 2: PPC armonizzato (120 simulazioni) + figure + report.
#
# Stesso schema di ciclo di vita della fase 1, con una differenza voluta: lo stato
# riconciliato non e `run_status.json` (che descrive la fase 1) ma il report del
# PPC in `ppc/`. L'exit code reale del pipeline e scritto in `pipeline_rc.txt` e
# viene usato cosi com'e (`--no-reconcile`), senza assoluzioni.
set -uo pipefail
run="$1"
base="$2"
project="$3"
prior="$4"
prior_sha="$5"
params="$6"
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
    "$python_bin" -u "$run/code/finalize_run.py" "$run" "$rc" \
        --exit-file ppc/job_exit_ppc.json --no-reconcile
    exit $?
}

fail_prereq() {
    reason="$1"
    code="${2:-2}"
    echo "PREREQUISITO FALLITO: $reason" >&2
    set +e
    if [ -f "$run/code/finalize_run.py" ]; then
        "$python_bin" -u "$run/code/finalize_run.py" --fail "$reason" \
            --exit-code "$code" --exit-file ppc/job_exit_ppc.json --no-reconcile "$run"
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
    fail_prereq "test locali falliti: il PPC NON parte" 2
fi

samples_control="$run/samples/controllo_ufficiale/controllo_ufficiale_samples_physical.csv"
samples_nsf6="$run/samples/nsf6_ricostruito/nsf6_ricostruito_samples_physical.csv"
for required in "$run/run_status.json" "$run/target/target.json" \
                "$run/target/analysis_options.pickle" "$samples_control" "$samples_nsf6"; do
    if [ ! -f "$required" ]; then
        fail_prereq "artefatto della fase 1 assente: $required" 2
    fi
done

: > "$rc_file"
(
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -USR1 "$pipeline_pid" 2>/dev/null; fi' USR1
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -TERM "$pipeline_pid" 2>/dev/null; fi' TERM
    trap 'if [ -n "${pipeline_pid:-}" ]; then kill -INT "$pipeline_pid" 2>/dev/null; fi' INT
    "$python_bin" -u "$run/code/run_pipeline_ppc.py" --run "$run" \
      --prior "$prior" --prior-sha256 "$prior_sha" --params "$params" \
      --samples "controllo_ufficiale=$samples_control" \
      --samples "nsf6_ricostruito=$samples_nsf6" \
      --n-circuits 20 --draw-seed 2026093002 \
      --sim-seeds 2026093011,2026093012,2026093013 --analysis-seed 2026093003 \
      --workers "${SLURM_CPUS_PER_TASK:-8}" --per-sim-walltime 3000 \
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
