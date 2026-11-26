#!/usr/bin/env bash
# Job dell'inventario UTSA: unittest PRIMA, poi l'analisi; l'archivio viene
# costruito anche se i test o l'analisi falliscono (con i log Slurm dentro).
set -euo pipefail
run="$1"; data_root="$2"; models="$3"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}" || { echo 'Usare sbatch' >&2; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p "$MPLCONFIGDIR"
cd "$run/code"
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import json
import sys
from pathlib import Path
import inventario_utsa as inv
run, rc = Path(sys.argv[1]), int(sys.argv[2])
(run / "job_exit.json").write_text(json.dumps({"exit_code": rc}) + "\n")
status = run / "run_status.json"
state = json.loads(status.read_text()).get("state") if status.exists() else None
if state != "finished":
    status.write_text(json.dumps({"state": "failed_before_finish", "exit_code": rc,
                                  "note": "leggere slurm_*.err (test o analisi)"}) + "\n")
    inv.build_archive(run)
PY
}
trap finalize EXIT
"$python" -B -m unittest discover -s . -p 'test_*.py' -v
"$python" -B inventario_utsa.py --data-root "$data_root" --modelli "$models" --run "$run"
