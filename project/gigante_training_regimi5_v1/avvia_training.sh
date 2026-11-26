#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY=${GIGANTE_PYTHON:-/scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/.venv/bin/python}
[[ -x "$PY" ]] || { echo "Ambiente Gigante non trovato: $PY" >&2; exit 1; }
"$PY" "$ROOT/verify_package.py"
mkdir -p "$ROOT/runs"
OUT=$(mktemp -d "$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)_regimi5_XXXXXX")
rmdir -- "$OUT"
ARGS=(--out "$OUT")
if [[ $# -ge 1 ]]; then ARGS+=(--source-run "$1"); fi
"$PY" "$ROOT/design.py" "${ARGS[@]}"
printf '%s\n' "$PY" > "$OUT/PYTHON_PATH.txt"
JOB=$(sbatch --parsable --partition=ulow --cpus-per-task=8 --mem=16G --time=06:00:00 --job-name=gd_train5 --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" > "$OUT/JOB_ID.txt"
printf 'Job %s\nRun: %s\n8192 circuiti IID (6144 train, 1024 validation, 1024 test); sei fit. Massimo 9400 simulazioni C.\nA fine job scaricare: %s/report_gigante_training_regimi5.tar.gz\n' "$JOB" "$OUT" "$OUT"
