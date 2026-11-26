#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
MODEL="${1:-ringing4}"; N="${2:-512}"
[[ "$MODEL" == paper4 || "$MODEL" == ringing4 ]] || exit 2
[[ "$N" == 512 || "$N" == 1024 || "$N" == 2048 ]] || { echo 'Budget ammessi: 512, 1024, 2048 circuiti'; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Prima: bash hpc/setup_env.sh'; exit 2; }
.venv/bin/python verify_package.py
mkdir -p runs; RUN="$(date -u +%Y%m%dT%H%M%SZ)_${MODEL}_n${N}";mkdir "runs/$RUN"
.venv/bin/python freeze_run.py "$RUN"
JOB=$(sbatch --parsable --job-name=gd_sbi --partition=ulow --cpus-per-task=8 --mem=16G --time=12:00:00 --chdir="$ROOT" --output="runs/$RUN/slurm_%j.out" --error="runs/$RUN/slurm_%j.err" "runs/$RUN/job_snapshot.sh" train "$MODEL" "$RUN" "$N")
printf '%s\n' "$JOB" > "runs/$RUN/JOB_ID.txt"
printf 'Job %s; %s circuiti + 25 simulazioni test + 13 al punto di riferimento; risultati %s/runs/%s\n' "$JOB" "$N" "$ROOT" "$RUN"
