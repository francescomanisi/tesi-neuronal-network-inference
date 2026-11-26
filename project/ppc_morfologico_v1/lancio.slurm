#!/usr/bin/env bash
set -euo pipefail
run="$1"
out="$2"
params="$3"
source /scratch1/fmanisi/tesi_automind/env_automind/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/matplotlib_cache"
mkdir -p "$MPLCONFIGDIR"
finalize() {
  rc=$?
  trap - EXIT
  set +e
  python "$out/code/plot_report.py" "$run" "$out" "$rc"
  report_rc=$?
  if (( report_rc != 0 && rc == 0 )); then rc=6; fi
  exit "$rc"
}
trap finalize EXIT
python "$out/code/verifica_pacchetto.py" "$out/code"
python "$out/code/prepare_ppc.py" "$run" "$params" --verify "$out/inputs.json"
rc_total=0
for name in posterior_temporal_4feat posterior_temporale_morfologico_6feat; do
  set +e
  timeout --signal=TERM --kill-after=30s 3300s python -u "$out/code/simulate_ppc.py" \
    --samples "$run/samples/$name/${name}_samples_physical.csv" \
    --model-dir "$run/models/$name" --target-dir "$run/target" --params "$params" \
    --out "$out/ppc/$name" --n-candidates 20 --seed 2026092503
  rc=$?
  set -e
  printf '%s\n' "$rc" > "$out/${name}_exit.txt"
  if (( rc != 0 )); then rc_total=$rc; fi
done
python "$out/code/prepare_ppc.py" "$run" "$params" --verify "$out/inputs.json"
exit "$rc_total"
