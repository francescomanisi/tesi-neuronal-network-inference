#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${1:-/scratch1/fmanisi/automind_sara_test/gigante_scaling_v1/runs/20261023T095710Z_scaling_lSwvdE}"
PY="${GIGANTE_PYTHON:-/scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/.venv/bin/python}"
[[ -x "$PY" ]] || { echo 'Python non trovato: impostare GIGANTE_PYTHON alla .venv del pacchetto Gigante originale'; exit 2; }
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
cd "$ROOT"
"$PY" verify_package.py
mkdir -p runs
OUT=$(mktemp -d "$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)_pilota_XXXXXX")
rmdir "$OUT"
"$PY" prepare.py --source-run "$SOURCE" --out "$OUT"
printf '%s\n' "$PY" > "$OUT/PYTHON_PATH.txt"
JOB=$(sbatch --parsable --job-name=gd_pilota --partition=ulow --cpus-per-task=4 --mem=8G --time=01:00:00 --chdir="$OUT/code" --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" > "$OUT/JOB_ID.txt"
printf 'Job %s: massimo 416 simulazioni C, nessun training.\nRun: %s\nA fine job scaricare: %s/report_gigante_pilota_reale.tar.gz\n' "$JOB" "$OUT" "$OUT"
