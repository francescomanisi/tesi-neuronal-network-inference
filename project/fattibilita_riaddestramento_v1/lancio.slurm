#!/usr/bin/env bash
set -euo pipefail
out="$1"; base="$2"; run="$3"; prior="$4"; prior_sha="$5"; params="$6"; project="$7"
source "$project/env_automind/bin/activate"
python="$project/env_automind/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$out/matplotlib_cache"
cd "$out/code"
finalize() {
  rc=$?
  "$python" -B - "$out" "$rc" <<'PY'
import sys,json,tarfile
from pathlib import Path
out=Path(sys.argv[1]);rc=int(sys.argv[2])
(out/'job_exit.json').write_text(json.dumps({'exit_code':rc})+'\n')
if not (out/'run_status.json').exists():
    (out/'run_status.json').write_text(json.dumps({'state':'preflight_failed','exit_code':rc})+'\n')
archive=out/'report_fattibilita_riaddestramento.tar.gz'
skip={'.pickle','.npz'}
with tarfile.open(archive,'w:gz') as tar:
    for f in sorted(out.rglob('*')):
        if (f.is_file() and f!=archive and f.suffix not in skip and 'matplotlib_cache' not in f.parts
                and '_brian2_cache' not in f.parts and 'cython_cache' not in f.parts):
            tar.add(f,arcname=str(f.relative_to(out)))
print('Archivio:',archive)
PY
}
trap finalize EXIT
"$python" -B verifica.py
"$python" -B -c 'import scipy,brian2,pandas,matplotlib,torch; print("Runtime presente")'
"$python" -B -m unittest -v test_fattibilita
"$python" -B run.py --out "$out" --base "$base" --options "$run/target/analysis_options.pickle" \
  --run "$run" --prior "$prior" --prior-sha256 "$prior_sha" --params "$params" \
  --limit-a 256 --n-sims 320 --sim-budget-s 23400
