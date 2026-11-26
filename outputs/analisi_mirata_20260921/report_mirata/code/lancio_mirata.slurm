#!/usr/bin/env bash
set -euo pipefail
run="$1"
baseline="$2"
models="$3"
previous_search="$4"
prior_run="$5"
test -n "${SLURM_JOB_ID:-}"
source /scratch1/fmanisi/tesi_automind/env_automind/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR"
finalize() {
    rc=$?
    trap - EXIT
    python - "$run" "$rc" <<'PY'
from pathlib import Path
import sys,json
(Path(sys.argv[1])/'job_exit.json').write_text(json.dumps({'exit_code':int(sys.argv[2])},indent=2)+'\n')
PY
    set +e
    python "$run/code/collect_report.py" "$run"
    report_rc=$?
    if (( report_rc != 0 )); then
        printf 'Creazione report fallita con codice %s; consultare log e rilanciare solo collect_report.py.\n' "$report_rc" >&2
        if (( rc == 0 )); then rc=6; fi
    fi
    exit "$rc"
}
trap finalize EXIT
python "$run/code/verifica_pacchetto.py" "$run/code"
python -u "$run/code/search_targeted.py" --baseline "$baseline" --models "$models" --previous-search "$previous_search" --prior-run "$prior_run" --output "$run"
