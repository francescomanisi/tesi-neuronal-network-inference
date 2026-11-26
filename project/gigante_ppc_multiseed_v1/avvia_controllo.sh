#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${1:?Indicare la cartella del run Gigante SBI completo}"
SOURCE="$(cd "$SOURCE" && pwd)"
PY="${GIGANTE_PYTHON:-$SOURCE/../../.venv/bin/python}"
[[ -x "$PY" ]] || { echo 'Python assente: impostare GIGANTE_PYTHON con il percorso della .venv originale'; exit 2; }
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
cd "$ROOT"
"$PY" verify_package.py
mkdir -p runs
OUT=$(mktemp -d "$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)_ppc_XXXXXX")
rmdir "$OUT"
"$PY" freeze.py --source-run "$SOURCE" --out "$OUT"
JOB=$(sbatch --parsable --job-name=gd_ppc --partition=ulow --cpus-per-task=8 --mem=16G --time=04:00:00 --chdir="$ROOT" --output="$OUT/slurm_%j.out" --error="$OUT/slurm_%j.err" "$OUT/code/hpc/job.sh" "$OUT" "$PY")
printf '%s\n' "$JOB" > "$OUT/JOB_ID.txt"
printf 'Job %s; 1377 simulazioni di controllo, nessun training. Risultati: %s\n' "$JOB" "$OUT"
