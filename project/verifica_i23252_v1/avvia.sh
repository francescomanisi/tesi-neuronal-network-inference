#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
source="$base/nuovi_dati_i23252"
export PYTHONDONTWRITEBYTECODE=1
"$python" -B "$package/verifica_pacchetto.py" "$package"
test -d "$source" || { echo "Manca: $source" >&2; exit 2; }
mkdir -p "$base/verifica_i23252"
run="$(mktemp -d "$base/verifica_i23252/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=06:00:00 --job-name=i23252_v4_v41 --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "$source")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nScarica: %s/report_i23252_v4_v41_da_condividere.tar.gz\n' "$job" "$run" "$run"
