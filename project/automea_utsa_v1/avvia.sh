#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$python" -B "$package/verifica_pacchetto.py" "$package"
source_run="$("$python" -B - "$base/validazione_burst_utsa" <<'PY'
from pathlib import Path
import sys
found=[p.parent for p in Path(sys.argv[1]).glob('*/slurm_job_id.txt') if p.read_text().strip().split(';')[0]=='144846']
if len(found)!=1:raise SystemExit('Attesa una sola cartella del job 144846. Trovate '+str(len(found))+'. Comunicare errore, non rilanciare il vecchio job.')
if len(list((found[0]/'recordings').glob('*/input.json')))!=8:raise SystemExit('Mancano registrazioni nel rapporto originale.')
print(found[0])
PY
)"
mkdir -p "$base/automea_utsa"
run="$(mktemp -d "$base/automea_utsa/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp -a "$package/." "$run/code/"
job="$(sbatch --parsable --partition=ulow --job-name=automea_utsa --cpus-per-task=2 --mem=16G --time=06:00:00 --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "$source_run")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nArchivio da condividere: %s/report_automea_utsa_da_condividere.tar.gz\n' "$job" "$run" "$run"
