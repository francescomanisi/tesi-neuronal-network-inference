#!/usr/bin/env bash
set -euo pipefail
OUT="${1:?Indicare la cartella del run di controllo da riprendere}"
OUT="$(cd "$OUT" && pwd)"
PY="${GIGANTE_PYTHON:?Impostare GIGANTE_PYTHON con il percorso della .venv originale}"
[[ -x "$PY" && -f "$OUT/code/experiment.py" && -f "$OUT/inputs/INPUT_MANIFEST.json" ]] || exit 2
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
JOB=$(sbatch --parsable --job-name=gd_ppc --partition=ulow --cpus-per-task=8 --mem=16G --time=04:00:00 --output="$OUT/slurm_resume_%j.out" --error="$OUT/slurm_resume_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" > "$OUT/RESUME_JOB_ID.txt"
printf 'Ripresa job %s; riuso soltanto risultati completi e compatibili\n' "$JOB"
