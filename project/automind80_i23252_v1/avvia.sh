#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
options="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
export PYTHONDONTWRITEBYTECODE=1
"$python" -B "$package/verifica_pacchetto.py" "$package"
test -f "$options" || { echo "Manca $options" >&2; exit 2; }
prior="$("$python" -B - "$base/verifica_i23252" <<'PY'
from pathlib import Path
import sys
found=[p.parent for p in Path(sys.argv[1]).glob('*/slurm_job_id.txt') if p.read_text().strip().split(';')[0]=='145153']
if len(found)!=1:raise SystemExit('Atteso un solo job145153, trovati '+str(len(found)))
print(found[0])
PY
)"
mkdir -p "$base/automind80_i23252"
run="$(mktemp -d "$base/automind80_i23252/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=03:00:00 --job-name=automind80_i23252 --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "$prior" "$options")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nScarica: %s/report_automind80_i23252_da_condividere.tar.gz\n' "$job" "$run" "$run"
