#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$python" -B "$package/verifica_pacchetto.py" "$package"
sources="$("$python" -B - "$base" <<'PY'
from pathlib import Path
import sys
base=Path(sys.argv[1])
for name,job in [('rilevatore_rete_utsa_v4','144936'),('validazione_burst_utsa','144846')]:
    found=[p.parent for p in (base/name).glob('*/slurm_job_id.txt') if p.read_text().strip().split(';')[0]==job]
    if len(found)!=1:raise SystemExit('Atteso un solo run '+job+' in '+name+', trovati '+str(len(found)))
    print(found[0])
PY
)"
mapfile -t paths <<< "$sources"
test -f "$base/sara_march2025.zip" || { echo 'Manca sara_march2025.zip' >&2; exit 2; }
mkdir -p "$base/verifica_v41_crt_march2025"
run="$(mktemp -d "$base/verifica_v41_crt_march2025/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=06:00:00 --job-name=v41_crt_mar25 --chdir="$run" --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "${paths[0]}" "${paths[1]}" "$base/sara_march2025.zip")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nScarica: %s/report_v41_crt_march2025_da_condividere.tar.gz\n' "$job" "$run" "$run"
