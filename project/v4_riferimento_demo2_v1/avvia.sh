#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
spikes="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2/target/spikes_seconds.pickle"
duration=250
if [ ! -f "$spikes" ]; then
  spikes="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/spikes_seconds_200p1.pickle"
  duration=200.1
  echo 'Uso la copia reale del riferimento limitata ai primi 200.1 s.'
fi
options="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
test -f "$spikes" || { echo "Manca il riferimento reale: $spikes" >&2; exit 2; }
test -f "$options" || { echo "Mancano le opzioni originali: $options" >&2; exit 2; }
expected=fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f
observed="$(sha256sum "$options")"; observed="${observed%% *}"
test "$observed" = "$expected" || { echo 'Hash opzioni diverso dal riferimento documentato' >&2; exit 2; }
"$python" -B "$package/verifica.py"
mkdir -p "$base/v4_riferimento_demo2"
run="$(mktemp -d "$base/v4_riferimento_demo2/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"; cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 \
  --mem=12G --time=1:00:00 --job-name=v4_demo2 --chdir="$run" \
  --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio.slurm" "$run" "$spikes" "$options" "$duration")"
printf 'Job: %s\nRiferimento: %s\nDurata richiesta: %s s\nScarica: %s/report_v4_riferimento_demo2.tar.gz\n' "$job" "$spikes" "$duration" "$run"
