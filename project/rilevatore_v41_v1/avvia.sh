#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
"$python" -B "$package/verifica.py"
utsa="$("$python" -B - "$base/rilevatore_rete_utsa_v4" <<'PY'
from pathlib import Path
import sys
found=[p.parent for p in Path(sys.argv[1]).glob('*/slurm_job_id.txt') if p.read_text().strip().split(';')[0]=='144936']
if len(found)!=1:raise SystemExit('Atteso un solo run UTSA144936; trovati '+str(len(found)))
print(found[0])
PY
)"
demo="$("$python" -B - "$base/v4_riferimento_demo2" <<'PY'
from pathlib import Path
import sys
found=list(Path(sys.argv[1]).glob('*/slurm_145110.out'))
if len(found)!=1:raise SystemExit('Atteso un solo riferimento Demo2 job145110')
print(found[0].parent)
PY
)"
compat="$("$python" -B - "$base/compatibilita_v4_automind" <<'PY'
from pathlib import Path
import sys
found=list(Path(sys.argv[1]).glob('*/slurm_145105.out'))
if len(found)!=1:raise SystemExit('Atteso un solo run compatibilita145105')
print(found[0].parent)
PY
)"
options="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/analysis_options.pickle"
test -f "$options"
mkdir -p "$base/rilevatore_v41"
run="$(mktemp -d "$base/rilevatore_v41/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code";cp "$package"/* "$run/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=2 \
  --mem=12G --time=3:00:00 --chdir="$run" --job-name=v41_regressione \
  --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio.slurm" "$run" "$utsa" "$demo" "$compat" "$options")"
printf 'Job: %s\nCartella: %s\nScarica: %s/report_v41_regressione.tar.gz\n' "$job" "$run" "$run"
