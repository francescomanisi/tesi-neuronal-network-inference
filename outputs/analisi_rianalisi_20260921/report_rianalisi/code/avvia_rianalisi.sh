#!/usr/bin/env bash
set -euo pipefail
trap 'printf "Controllo o comando fallito alla riga %s; nessun rilancio automatico.\n" "$LINENO" >&2' ERR
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
source_run="$base/esplorazione_prior/prior_20260921T102142Z_RX77f6"
baseline="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
test -x "$python_bin"
for item in run_status.json target/evaluation.pickle target/evaluation.json provenance/environment.json provenance/protected_inputs.json; do
    if [[ ! -r "$source_run/$item" ]]; then
        printf 'File necessario non leggibile: %s\n' "$source_run/$item" >&2
        exit 1
    fi
done
test -r "$baseline/target/spikes_seconds.pickle"
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
mkdir -p -- "$base/rianalisi_burst"
run="$(mktemp -d "$base/rianalisi_burst/qc_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.sh "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"
response="$(sbatch --parsable --job-name=AutoMIND_QC \
    --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=00:30:00 \
    --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
    "$run/code/lancio_rianalisi.slurm" "$run" "$source_run" "$baseline")"
job="${response%%;*}"
"$python_bin" - "$run" "$job" <<'PY'
import json,sys
from pathlib import Path
(Path(sys.argv[1])/'submission.json').write_text(json.dumps({'job_id':sys.argv[2],'run_dir':sys.argv[1],'new_simulations':0,'cpus':2,'memory':'16G','time_limit':'00:30:00'},indent=2)+'\n')
PY
printf 'Job: %s\nCartella: %s\nReport: %s/report_rianalisi_da_condividere.tar.gz\n' "$job" "$run" "$run"
