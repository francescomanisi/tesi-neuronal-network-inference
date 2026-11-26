#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
RUN="${1:?Nome RUN richiesto}";MODEL="${2:-ringing4}";N="${3:-512}"
[[ "$RUN" =~ ^[A-Za-z0-9_]+$ ]] || exit 2
[[ "$MODEL" == paper4 || "$MODEL" == ringing4 ]] || exit 2
[[ "$N" == 512 || "$N" == 1024 || "$N" == 2048 ]] || exit 2
[[ -d "runs/$RUN/code" ]] || { echo 'Snapshot del run mancante'; exit 2; }
sbatch --job-name=gd_sbi_resume --partition=ulow --cpus-per-task=8 --mem=16G --time=12:00:00 --chdir="$ROOT" --output="runs/$RUN/slurm_resume_%j.out" --error="runs/$RUN/slurm_resume_%j.err" "runs/$RUN/job_snapshot.sh" resume "$MODEL" "$RUN" "$N"
