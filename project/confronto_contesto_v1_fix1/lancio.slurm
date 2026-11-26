#!/usr/bin/env bash
set -uo pipefail
run="$1"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
archive="$run/report_confronto_contesto.tar.gz"
child=0
rc=0
forward() {
  if [ "$child" -ne 0 ]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
finish() {
  local code=$?
  if [ "$rc" -eq 0 ]; then rc=$code; fi
  if [ "$rc" -ne 75 ] && [ ! -s "$archive" ]; then
    if [ "$rc" -eq 0 ]; then rc=2; fi
    "$python_bin" -B "$run/code/run_confronto.py" finalize --run "$run" || true
  fi
  exit "$rc"
}
trap forward USR1 TERM INT
trap finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$run/matplotlib_cache"
export PILOTA_TEST_TMP="$run/test_tmp"
mkdir -p -- "$MPLCONFIGDIR" "$PILOTA_TEST_TMP"
phase=integrity
"$python_bin" -B "$run/code/verifica_pacchetto.py" "$run/code" || rc=$?
if [ "$rc" -eq 0 ]; then
  phase=tests
  "$python_bin" -B -m unittest discover -s "$run/code" -p 'test_*.py' -v || rc=$?
fi
if [ "$rc" -ne 0 ]; then
  "$python_bin" -B "$run/code/run_confronto.py" preflight-failed --run "$run" --phase "$phase" --exit-code "$rc" || true
  exit "$rc"
fi
"$python_bin" -B -u "$run/code/run_confronto.py" run --run "$run" &
child=$!
while true; do
  wait "$child"
  rc=$?
  kill -0 "$child" 2>/dev/null || break
done
exit "$rc"
