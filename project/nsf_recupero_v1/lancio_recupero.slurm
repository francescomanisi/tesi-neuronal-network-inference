#!/usr/bin/env bash
# Job di recupero: verifica del pacchetto, test locali, poi recover_run.py.
#
# Nessuna simulazione e nessun addestramento: rianalizza i simulation_raw.pickle
# gia conservati e rigenera figure, tabelle e rapporto in <run>/recupero_v1.
# L'exit code e quello di recover_run.py (0 completo, 3 parziale, 2 errore).
set -uo pipefail
run="$1"
code="$2"
project="$3"
python_bin="${NSF_PYTHON:-python}"

on_advance() {
    echo "SEGNALE USR1: limite di tempo vicino; il recupero scrive comunque il rapporto" >&2
}
trap on_advance USR1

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
export MPLCONFIGDIR="$run/matplotlib_cache_recupero"
if ! mkdir -p -- "$MPLCONFIGDIR"; then
    echo "PREREQUISITO FALLITO: creazione MPLCONFIGDIR $MPLCONFIGDIR" >&2
    exit 2
fi
if ! "$python_bin" "$code/verifica_pacchetto.py" "$code"; then
    echo "PREREQUISITO FALLITO: integrita del pacchetto (SHA256/LF)" >&2
    exit 2
fi
if ! "$python_bin" -m unittest discover -s "$code" -p 'test_*.py' -v; then
    echo "PREREQUISITO FALLITO: test locali falliti, il recupero NON parte" >&2
    exit 2
fi

"$python_bin" -u "$code/recover_run.py" --run "$run" &
child=$!
rc=0
while true; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
done
echo "Exit code recupero: $rc"
exit "$rc"
