#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
source_run="${1:-$base/verifica_v42/20261015T133454Z_2Rde55}"
resume="${2:-$base/ibrido_v42_automind/20261015T155507Z_Myh2wp}"
options="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/analysis_options.pickle"
mk1="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
for required in "$python" "$options" "$mk1" "$source_run/S_results.json" "$source_run/S_selection.json" "$resume/RESULTS.json"; do
  test -e "$required" || { printf 'PREREQUISITO MANCANTE: %s\n' "$required" >&2; exit 2; }
done
"$python" -B "$package/verifica.py"
mkdir -p "$base/ibrido_v42_automind_fix"
out="$(mktemp -d "$base/ibrido_v42_automind_fix/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --mem=48G --time=06:00:00 --signal=B:TERM@180 --chdir="$out" --job-name=ibrido42 \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/lancio.slurm" "$out" "$source_run" "$options" "$mk1" "$python" "$resume")"
printf 'Job: %s\nOutput: %s\nRiuso: 45 viste riuscite; ricalcolo solo 16 prove mancanti\nScarica a fine job: %s/report_ibrido_v42_automind_fix.tar.gz\n' "$job" "$out" "$out"
