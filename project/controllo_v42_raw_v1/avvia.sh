#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python="$project/env_automind/bin/python"
source_run="${1:-$base/verifica_v42/20261015T133454Z_2Rde55}"
options="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/analysis_options.pickle"
for required in "$python" "$options" "$source_run/S_results.json" "$source_run/S_selection.json"; do
  test -e "$required" || { printf 'PREREQUISITO MANCANTE: %s\n' "$required" >&2; exit 2; }
done
"$python" -B "$package/verifica.py"
mkdir -p "$base/controllo_v42_raw"
out="$(mktemp -d "$base/controllo_v42_raw/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --mem=48G --time=06:00:00 --chdir="$out" --job-name=v42_raw \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/lancio.slurm" "$out" "$source_run" "$options" "$python")"
printf 'Job: %s\nInput conservato: %s\nOutput: %s\nScarica a fine job: %s/report_controllo_v42_raw.tar.gz\n' "$job" "$source_run" "$out" "$out"
