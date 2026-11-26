#!/usr/bin/env bash
set -euo pipefail
OUT="$(cd "${1:?Indicare il percorso completo del run da riprendere}" && pwd)"
PY="${GIGANTE_PYTHON:-$(cat "$OUT/PYTHON_PATH.txt")}"
[[ -x "$PY" ]] || { echo 'Python non trovato'; exit 2; }
"$PY" "$OUT/code/verify_package.py"
"$PY" -c 'import sys;sys.path.insert(0,sys.argv[1]);import pilot_core as p;p.check_bundle(sys.argv[2])' "$OUT/code" "$OUT/inputs"
JOB=$(sbatch --parsable --job-name=gd_pilota --partition=ulow --cpus-per-task=4 --mem=8G --time=01:00:00 --chdir="$OUT/code" --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" >> "$OUT/RESUME_JOB_IDS.txt"
printf 'Ripresa job %s sullo stesso run: %s\n' "$JOB" "$OUT"
