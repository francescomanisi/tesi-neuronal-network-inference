#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
options="${1:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/analysis_options.pickle}"
test -f "$options" || { echo "Manca il file opzioni: $options" >&2; exit 2; }
"$python" -B "$package/verifica.py"
mkdir -p "$base/compatibilita_v4_automind"
run="$(mktemp -d "$base/compatibilita_v4_automind/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 \
  --mem=24G --time=6:00:00 --chdir="$run" --job-name=v4_automind \
  --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio.slurm" "$run" "$base" "$options")"
printf 'Job: %s\nCartella: %s\nScarica a fine job: %s/report_compatibilita_v4_automind.tar.gz\n' "$job" "$run" "$run"
