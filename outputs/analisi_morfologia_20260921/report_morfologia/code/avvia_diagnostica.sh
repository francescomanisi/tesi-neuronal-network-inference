#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
source_run="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
test -x "$python_bin"
test -r "$source_run/target/analysis.pickle"
test -r "$source_run/target/spikes_seconds.pickle"
test -r "$source_run/candidates/001/simulation_raw.pickle"
test -r "$source_run/provenance/params_loaded.pickle"
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
mkdir -p -- "$base/controlli_morfologia"
out="$(mktemp -d "$base/controlli_morfologia/demo2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$out/code"
cp -- "$package_dir"/*.py "$package_dir"/*.sh "$package_dir"/*.slurm "$package_dir"/*.md "$package_dir"/SHA256SUMS "$out/code/"
"$python_bin" "$out/code/verifica_pacchetto.py" "$out/code"
job="$(sbatch --parsable --job-name=AutoMIND_Burst_Diagnostic \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=00:30:00 \
    --chdir="$out" --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
    "$out/code/lancio_diagnostica.slurm" "$source_run" "$out")"
printf 'Job: %s\nRisultati: %s\nArchivio a fine job: %s/report_morfologia_da_condividere.tar.gz\n' "$job" "$out" "$out"
printf '%s\n' "$job" > "$out/job_id.txt"
