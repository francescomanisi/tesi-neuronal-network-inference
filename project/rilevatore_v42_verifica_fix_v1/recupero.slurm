#!/usr/bin/env bash
set -euo pipefail
out="$1"; source_run="$2"; python="$3"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$out/code"
finalize() {
  rc=$?
  trap - EXIT
  "$python" -B - "$out" "$rc" <<'PY'
import json,sys,tarfile
from pathlib import Path
p=Path(sys.argv[1]);rc=int(sys.argv[2])
(p/'job_exit.json').write_text(json.dumps({'exit_code':rc})+'\n')
if rc:
    status=json.loads((p/'run_status.json').read_text()) if (p/'run_status.json').exists() else {}
    status.update(state='recovery_failed',exit_code=rc)
    (p/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
archive=p/'report_verifica_v42_fix.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    for f in sorted(p.rglob('*')):
        if f.is_file() and f!=archive and f.suffix not in ('.pickle','.npz') and '__pycache__' not in f.parts:
            tar.add(f,arcname=str(f.relative_to(p)))
print('Archivio:',archive)
PY
  exit "$rc"
}
trap finalize EXIT
"$python" -B verifica.py
"$python" -B -m unittest -v test_recupero
"$python" -B recupera.py --source "$source_run" --out "$out"
