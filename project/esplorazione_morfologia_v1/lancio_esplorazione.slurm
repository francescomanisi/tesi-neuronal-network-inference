#!/usr/bin/env bash
# Job dell'esplorazione della morfologia: integrita, test locali, poi run_esplorazione.py.
# Exit code di run_esplorazione.py (0 ok, 3 parziale, 2 errore).
set -uo pipefail
run="$1"
code="$2"
project="$3"
prior="$4"
prior_sha="$5"
params="$6"
python_bin="${NSF_PYTHON:-python}"

trap 'echo "SEGNALE USR1: limite di tempo vicino" >&2' USR1

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "SLURM_JOB_ID assente: questo script gira solo dentro un job Slurm." >&2
    exit 2
fi
if ! source "$project/env_automind/bin/activate"; then
    echo "PREREQUISITO FALLITO: attivazione ambiente $project/env_automind" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache_morfologia"
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    echo "PREREQUISITO FALLITO: creazione MPLCONFIGDIR $MPLCONFIGDIR" >&2
    exit 2
fi
if ! "$python_bin" "$code/verifica_pacchetto.py" "$code"; then
    echo "PREREQUISITO FALLITO: integrita del pacchetto (SHA256/LF)" >&2
    exit 2
fi
if ! "$python_bin" -m unittest discover -s "$code" -p 'test_*.py' -v; then
    echo "PREREQUISITO FALLITO: test locali falliti, l'esplorazione NON parte" >&2
    exit 2
fi

"$python_bin" -u "$code/run_esplorazione.py" --run "$run" --prior "$prior" \
  --prior-sha256 "$prior_sha" --params "$params" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --per-sim-walltime 3000 --repeats 3 --n-all 30 --n-morph 10 &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done
echo "Exit code esplorazione: $rc"
exit "$rc"
