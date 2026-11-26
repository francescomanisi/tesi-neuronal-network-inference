#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
baseline="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
models="$base/demo2_data"
previous_search="$base/ricerca_circuiti/step2_20260921T084812Z_fCVRWY"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
test -x "$python_bin"
for rel in target/analysis.pickle target/spikes_seconds.pickle target/reference_check.json provenance/environment.json provenance/input_hashes_before.json candidates/001/params_input.pickle candidates/001/status.json candidates/001/simulation_raw.pickle; do
    test -r "$baseline/$rel"
done
test -r "$models/5065886_posterior.pickle"
test -r "$models/5065886_MK1_params_dict_analysis_updated.pickle"
test -r "$models/5065886_prior.pickle"
test -r "$previous_search/tables/parameters.json"
for cid in high_density_018 high_density_043; do
    test -r "$previous_search/discovery/$cid/params_input.pickle"
done
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
mkdir -p -- "$base/esplorazione_prior"
run="$(mktemp -d "$base/esplorazione_prior/prior_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.sh "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"
"$python_bin" "$run/code/verifica_pacchetto.py" "$run/code"
set +e
response="$(sbatch --parsable --job-name=AutoMIND_Prior200 \
    --nodes=1 --ntasks=1 --cpus-per-task=20 --mem=40G --time=01:00:00 \
    --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
    "$run/code/lancio_ricerca.slurm" "$run" "$baseline" "$models" "$previous_search" 2>"$run/submission_error.txt")"
rc=$?
set -e
if (( rc != 0 )); then
    cat -- "$run/submission_error.txt"
    printf 'Sottomissione fallita; cartella: %s\n' "$run"
    exit "$rc"
fi
job="${response%%;*}"
"$python_bin" - "$run" "$job" <<'PY'
from pathlib import Path
import json, sys
run=Path(sys.argv[1])
(run/'submission.json').write_text(json.dumps({'job_id':sys.argv[2], 'run_dir':str(run), 'cpus':20,'memory':'40G','time_limit':'01:00:00','discovery_circuits':200,'max_total_simulations':224},indent=2)+'\n')
PY
printf 'Job: %s\nCartella: %s\nArchivio finale: %s/report_prior_da_condividere.tar.gz\n' "$job" "$run" "$run"
