#!/usr/bin/env bash
set -euo pipefail
source_run="$1"
out="$2"
test -n "${SLURM_JOB_ID:-}"
source /scratch1/fmanisi/tesi_automind/env_automind/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$out/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR"
python "$out/code/verifica_pacchetto.py" "$out/code"
python -u "$out/code/diagnostica_burst.py" --run "$source_run" --output "$out"
