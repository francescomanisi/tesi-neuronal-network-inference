#!/usr/bin/env bash
# Eseguire con bash: crea un run nuovo e sottomette un solo job da 20 candidati.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
reference=/scratch1/fmanisi/tesi_automind/demo2_data/example_raw_data.npz
models="$base/demo2_data"
command -v sbatch >/dev/null
test -x "$python_bin"
test -r "$reference"
for name in 5065886_posterior.pickle 5065886_MK1_params_dict_analysis_updated.pickle 5065886_MK1_summary_data_merged.csv; do
    test -r "$models/$name"
done
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
mkdir -p -- "$base/benchmark_riferimento"
run_dir="$(mktemp -d "$base/benchmark_riferimento/demo2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
# Fotografia del codice: modifiche successive alla cartella caricata non alterano il job in coda.
mkdir -- "$run_dir/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.slurm "$package_dir"/*.sh "$package_dir"/*.txt "$package_dir"/SHA256SUMS "$run_dir/code/"
"$python_bin" "$run_dir/code/verifica_pacchetto.py" "$run_dir/code"
set +e
job_response="$(sbatch --parsable --job-name=AutoMIND_Demo2_Benchmark \
    --nodes=1 --ntasks=1 --cpus-per-task=20 --mem=40G --time=01:00:00 \
    --chdir="$run_dir" --output="$run_dir/slurm_%j.out" --error="$run_dir/slurm_%j.err" \
    "$run_dir/code/lancio_benchmark.slurm" "$run_dir" "$reference" "$models" 2>"$run_dir/submission_error.txt")"
submit_rc=$?
set -e
if (( submit_rc != 0 )); then
    cat -- "$run_dir/submission_error.txt"
    printf 'Sottomissione non riuscita; dettagli in: %s\n' "$run_dir"
    exit "$submit_rc"
fi
job_id="${job_response%%;*}"
"$python_bin" - "$run_dir" "$job_id" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
run, job = Path(sys.argv[1]), sys.argv[2]
(run / 'submission.json').write_text(json.dumps({
    'job_id': job, 'run_dir': str(run), 'submitted_utc': datetime.now(timezone.utc).isoformat(),
    'requested_cpus': 20, 'requested_memory': '40G', 'requested_walltime': '01:00:00'
}, indent=2) + '\n', encoding='utf-8')
PY
printf 'Job sottomesso: %s\nCartella risultati: %s\n' "$job_id" "$run_dir"
printf 'A fine job: %s/report_da_condividere.tar.gz\n' "$run_dir"
