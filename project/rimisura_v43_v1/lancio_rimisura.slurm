#!/usr/bin/env bash
set -uo pipefail
run="$1"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
archive="$run/report_rimisura_v43.tar.gz"
child=0
rc=0
reason='Pipeline terminata senza archivio'
forward() {
  if [ "$child" -ne 0 ]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
finish() {
  local code=$?
  if [ "$rc" -eq 0 ]; then rc=$code; fi
  if [ "$rc" -ne 75 ] && [ ! -s "$archive" ]; then
    if [ "$rc" -eq 0 ]; then rc=2; fi
    "$python_bin" -B "$run/code/finalizza_errore.py" "$run" "$rc" "$reason" || true
  fi
  exit "$rc"
}
trap forward USR1 TERM INT
trap finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache"
export PILOTA_TEST_TMP="$run/test_tmp"
mkdir -p -- "$MPLCONFIGDIR" "$PILOTA_TEST_TMP"
"$python_bin" -B "$run/code/verifica_pacchetto.py" "$run/code" || rc=$?
if [ "$rc" -eq 0 ]; then
  "$python_bin" -B -m unittest discover -s "$run/code" -p 'test_*.py' -v || rc=$?
fi
rm -rf -- "$PILOTA_TEST_TMP"
if [ "$rc" -ne 0 ]; then
  reason='Verifica integrita o test sul nodo falliti'
  exit "$rc"
fi
"$python_bin" -B -u "$run/code/rimisura.py" --output "$run" &
child=$!
while true; do
  wait "$child"
  rc=$?
  kill -0 "$child" 2>/dev/null || break
done
exit "$rc"
