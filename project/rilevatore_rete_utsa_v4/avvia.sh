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
root=Path(sys.argv[1]);found=[]
for p in root.glob('*/slurm_job_id.txt'):
    if p.read_text().strip().split(';')[0]=='144846':found.append(p.parent)
if len(found)!=1:raise SystemExit('Attesa una sola cartella del job 144846; trovate '+str(len(found))+'. Non rilanciare il vecchio job: comunicare questo messaggio.')
if len(list((found[0]/'recordings').glob('*/input.json')))!=8:raise SystemExit('Il rapporto precedente non contiene otto registrazioni.')
print(found[0])
PY
)"
mkdir -p "$base/rilevatore_rete_utsa_v4"
run="$(mktemp -d "$base/rilevatore_rete_utsa_v4/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp -a "$package/." "$run/code/"
job="$(sbatch --parsable --partition=ulow --job-name=rete_utsa_v4 --cpus-per-task=2 --mem=12G --time=03:00:00 --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "$source_run")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nDa scaricare a fine job: %s/report_rilevatore_rete_utsa_v4_da_condividere.tar.gz\n' "$job" "$run" "$run"
