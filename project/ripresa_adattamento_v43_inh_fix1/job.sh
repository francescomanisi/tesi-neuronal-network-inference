#!/usr/bin/env bash
set -euo pipefail
ROOT=$1
WORK=$2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec /scratch1/fmanisi/tesi_automind/env_automind/bin/python -B -u "$ROOT/resume.py" execute --work "$WORK"
