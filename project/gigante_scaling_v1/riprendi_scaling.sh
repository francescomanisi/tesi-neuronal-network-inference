#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?Indicare il percorso del run scaling da riprendere}"
OUT="$(cd "$OUT" && pwd)"
case "$OUT" in "$ROOT"/runs/*) ;; *) echo 'Il run deve appartenere a questo pacchetto/runs'; exit 2;; esac
[[ "$(cat "$OUT/STATUS.txt")" != complete ]] || { echo 'Run gia completo: non serve rilanciarlo'; exit 0; }
[[ "$(cat "$OUT/STATUS.txt")" != needs_numerical_review ]] || { echo 'Controllo numerico da esaminare: leggere APRI_QUI.html prima di una nuova campagna'; exit 2; }
PY="${GIGANTE_PYTHON:-$(cat "$OUT/PYTHON_PATH.txt")}"
[[ -x "$PY" ]] || { echo 'Impostare GIGANTE_PYTHON al python originale'; exit 2; }
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
"$PY" "$OUT/code/verify_package.py"
JOB=$(sbatch --parsable --job-name=gd_scale --partition=ulow --cpus-per-task=8 --mem=16G --time=04:00:00 --chdir="$ROOT" --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" >> "$OUT/JOB_ID.txt"
printf 'Ripresa job %s, snapshot e cache del run %s\n' "$JOB" "$OUT"
