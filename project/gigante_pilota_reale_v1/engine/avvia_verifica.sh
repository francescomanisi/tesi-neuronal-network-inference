#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
MODEL="${1:-ringing4}"
[[ "$MODEL" == paper4 || "$MODEL" == ringing4 ]] || { echo 'Usare paper4 o ringing4'; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Prima: bash hpc/setup_env.sh'; exit 2; }
.venv/bin/python verify_package.py
mkdir -p runs
RUN="$(date -u +%Y%m%dT%H%M%SZ)_${MODEL}_numerics"
mkdir "runs/$RUN"
.venv/bin/python freeze_run.py "$RUN"
JOB=$(sbatch --parsable --job-name=gd_numerics --partition=ulow --cpus-per-task=4 --mem=12G --time=04:00:00 --chdir="$ROOT" --output="runs/$RUN/slurm_%j.out" --error="runs/$RUN/slurm_%j.err" "runs/$RUN/job_snapshot.sh" numerics "$MODEL" "$RUN")
printf '%s\n' "$JOB" > "runs/$RUN/JOB_ID.txt"
printf 'Job %s; risultati: %s/runs/%s\n' "$JOB" "$ROOT" "$RUN"
