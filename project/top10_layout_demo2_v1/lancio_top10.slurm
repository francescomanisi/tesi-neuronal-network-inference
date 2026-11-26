#!/usr/bin/env bash
set -uo pipefail
run="$1"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
child=0
forward() {
  if [ "$child" -ne 0 ]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap forward USR1 TERM INT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR"
rc=0
"$python_bin" -B "$run/code/verifica_pacchetto.py" "$run/code" || rc=$?
if [ "$rc" -eq 0 ]; then
  "$python_bin" -B -m unittest discover -s "$run/code" -p 'test_*.py' -v > "$run/selftests.log" 2>&1 || rc=$?
fi
if [ "$rc" -ne 0 ]; then
  cat -- "$run/selftests.log" >&2
  "$python_bin" -B "$run/code/finalizza_top10.py" "$run" "$rc" 'Integrita o test falliti'
  exit "$rc"
fi
echo 'Test tecnici superati. Inizio preflight scientifico e completamento candidati.'
"$python_bin" -B -u "$run/code/top10_driver.py" --output "$run" &
child=$!
while true; do
  wait "$child"
  rc=$?
  kill -0 "$child" 2>/dev/null || break
done
if [ "$rc" -ne 0 ] && [ "$rc" -ne 75 ] && [ ! -s "$run/report_top10_layout_demo2.tar.gz" ]; then
  "$python_bin" -B "$run/code/finalizza_top10.py" "$run" "$rc" 'Pipeline terminata senza archivio'
fi
exit "$rc"
