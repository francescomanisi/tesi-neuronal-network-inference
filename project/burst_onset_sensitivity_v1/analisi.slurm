#!/usr/bin/env bash
set -euo pipefail
pkg=$1
base=$2
run=$3
shift 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
"$python" -B "$pkg/run_audit.py" --base "$base" --out "$run/results" "$@"
tar -C "$run" -czf "$run/report_burst_onset.tar.gz" results inventory
