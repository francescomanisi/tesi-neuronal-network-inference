#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 ]] || { echo 'Uso: bash riprendi_training.sh /percorso/run' >&2; exit 1; }
OUT=$(cd -- "$1" && pwd)
PY=$(cat "$OUT/PYTHON_PATH.txt")
"$PY" "$OUT/code/verify_package.py"
JOB=$(sbatch --parsable --partition=ulow --cpus-per-task=8 --mem=16G --time=06:00:00 --job-name=gd_train5 --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" >> "$OUT/RESUME_JOB_IDS.txt"
printf 'Ripresa job %s; cache e input del run %s\n' "$JOB" "$OUT"
