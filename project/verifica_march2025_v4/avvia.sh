#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$python" -B "$package/verifica_pacchetto.py" "$package"
dev_source="$("$python" -B - "$base/validazione_burst_utsa" <<'PY'
from pathlib import Path
import sys
found=[p.parent for p in Path(sys.argv[1]).glob('*/slurm_job_id.txt') if p.read_text().strip().split(';')[0]=='144846']
if len(found)!=1:raise SystemExit('Attesa una sola cartella del job 144846; trovate '+str(len(found))+'. Comunicare questo messaggio.')
if len(list((found[0]/'recordings').glob('*/input.json')))!=8:raise SystemExit('Il rapporto 144846 non contiene otto registrazioni.')
print(found[0])
PY
)"
# Sorgente: SOLO sara_march2025.zip (oppure i percorsi passati come argomenti).
if [ "$#" -gt 0 ]; then roots=("$@"); else roots=("$base/sara_march2025.zip"); fi
for r in "${roots[@]}"; do test -e "$r" || { echo "Sorgente inesistente: $r" >&2; exit 2; }; done
mkdir -p "$base/verifica_march2025_v4"
run="$(mktemp -d "$base/verifica_march2025_v4/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp -a "$package/." "$run/code/"
job="$(sbatch --parsable --partition=ulow --job-name=verifica_mar25_v4 --cpus-per-task=2 --mem=16G --time=04:00:00 --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" "$run/code/lancio.slurm" "$run" "$dev_source" "${roots[@]}")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Job: %s\nCartella: %s\nSorgente: %s\nDa scaricare a fine job: %s/report_verifica_march2025_v4_da_condividere.tar.gz\n' "$job" "$run" "${roots[*]}" "$run"
