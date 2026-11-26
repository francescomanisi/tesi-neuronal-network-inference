#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
baseline="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
models="$base/demo2_data"
previous_search="$base/ricerca_circuiti/step2_20260921T084812Z_fCVRWY"
prior_run="$base/esplorazione_prior/prior_20260921T102142Z_RX77f6"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
test -x "$python_bin"
for rel in target/analysis.pickle target/spikes_seconds.pickle target/reference_check.json provenance/environment.json provenance/input_hashes_before.json; do
    test -r "$baseline/$rel" || { printf 'Manca: %s\n' "$baseline/$rel"; exit 1; }
done
for name in 5065886_posterior.pickle 5065886_MK1_params_dict_analysis_updated.pickle 5065886_prior.pickle; do
    test -r "$models/$name" || { printf 'Manca: %s\n' "$models/$name"; exit 1; }
done
for rel in discovery/prior_108/params_input.pickle discovery/prior_187/params_input.pickle tables/parameters.json provenance/protected_inputs.json; do
    test -r "$prior_run/$rel" || { printf 'Manca: %s\n' "$prior_run/$rel"; exit 1; }
done
for rel in discovery/high_density_043/params_input.pickle tables/parameters.json; do
    test -r "$previous_search/$rel" || { printf 'Manca: %s\n' "$previous_search/$rel"; exit 1; }
done
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
mkdir -p -- "$base/ricerca_mirata"
run="$(mktemp -d "$base/ricerca_mirata/mirata_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.sh "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"
"$python_bin" "$run/code/verifica_pacchetto.py" "$run/code"
set +e
response="$(sbatch --parsable --job-name=AutoMIND_Mirata200 \
    --nodes=1 --ntasks=1 --cpus-per-task=20 --mem=40G --time=02:00:00 \
    --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
    "$run/code/lancio_mirata.slurm" "$run" "$baseline" "$models" "$previous_search" "$prior_run" 2>"$run/submission_error.txt")"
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
import json,sys
run=Path(sys.argv[1])
(run/'submission.json').write_text(json.dumps({'job_id':sys.argv[2],'run_dir':str(run),'cpus':20,'memory':'40G','time_limit':'02:00:00','discovery_circuits':200,'max_total_simulations':227},indent=2)+'\n')
PY
printf 'Job: %s\nCartella: %s\nArchivio finale: %s/report_mirata_da_condividere.tar.gz\n' "$job" "$run" "$run"
