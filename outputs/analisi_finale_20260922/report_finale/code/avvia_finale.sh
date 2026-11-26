#!/usr/bin/env bash
set -euo pipefail
trap 'printf "Comando fallito alla riga %s; nessun rilancio automatico.\n" "$LINENO" >&2' ERR
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
test -x "$python_bin"
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
"$python_bin" "$package_dir/audit_saved.py" --base "$base" --preflight
mkdir -p -- "$base/valutazione_finale"
run="$(mktemp -d "$base/valutazione_finale/finale_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"
"$python_bin" "$run/code/verifica_pacchetto.py" "$run/code"
response="$(sbatch --parsable --job-name=AutoMIND_AuditFinale \
    --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=02:00:00 \
    --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
    "$run/code/lancio_finale.slurm" "$run" "$base")"
job="${response%%;*}"
"$python_bin" - "$run" "$job" <<'PY'
from pathlib import Path
import sys,json
(Path(sys.argv[1])/'submission.json').write_text(json.dumps({'job_id':sys.argv[2],'run_dir':sys.argv[1],'new_simulations':0,'archived_runs':583,'cpus':2,'memory':'16G','time_limit':'02:00:00'},indent=2)+'\n')
PY
printf 'Job: %s\nCartella: %s\nReport: %s/report_finale_da_condividere.tar.gz\n' "$job" "$run" "$run"
