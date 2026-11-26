#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${1:-/scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/runs/20261022T111022Z_ringing4_n1024}"
SOURCE="$(cd "$SOURCE" && pwd)"
PY="${GIGANTE_PYTHON:-$SOURCE/../../.venv/bin/python}"
[[ -x "$PY" ]] || { echo 'Python non trovato: impostare GIGANTE_PYTHON alla .venv del pacchetto Gigante originale'; exit 2; }
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
cd "$ROOT"
"$PY" verify_package.py
mkdir -p runs
OUT=$(mktemp -d "$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)_scaling_XXXXXX")
rmdir "$OUT"
"$PY" design.py --source-run "$SOURCE" --out "$OUT"
printf '%s\n' "$PY" > "$OUT/PYTHON_PATH.txt"
JOB=$(sbatch --parsable --job-name=gd_scale --partition=ulow --cpus-per-task=8 --mem=16G --time=04:00:00 --chdir="$ROOT" --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" > "$OUT/JOB_ID.txt"
printf 'Job %s; fino a 7520 nuove simulazioni, dataset 1024/2048/4096 e nove modelli.\nRun: %s\nReport da scaricare a fine job: %s/report_gigante_scaling.tar.gz\n' "$JOB" "$OUT" "$OUT"
