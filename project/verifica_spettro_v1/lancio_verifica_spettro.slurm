#!/usr/bin/env bash
# Job di verifica dello spettro: integrita, test locali, poi run_verifica.py.
# Nessun training e nessuna simulazione; exit code di run_verifica.py (0 ok, 2 errore).
set -uo pipefail
run="$1"
code="$2"
project="$3"
training_zip="$4"
member="$5"
csv_bytes="$6"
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
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache_spettro"
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    echo "PREREQUISITO FALLITO: creazione MPLCONFIGDIR $MPLCONFIGDIR" >&2
    exit 2
fi
if ! "$python_bin" "$code/verifica_pacchetto.py" "$code"; then
    echo "PREREQUISITO FALLITO: integrita del pacchetto (SHA256/LF)" >&2
    exit 2
fi
if ! "$python_bin" -m unittest discover -s "$code" -p 'test_*.py' -v; then
    echo "PREREQUISITO FALLITO: test locali falliti, la verifica NON parte" >&2
    exit 2
fi

"$python_bin" -u "$code/run_verifica.py" --run "$run" --training-zip "$training_zip" \
  --member "$member" --expected-csv-bytes "$csv_bytes" &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done
echo "Exit code verifica: $rc"
exit "$rc"
