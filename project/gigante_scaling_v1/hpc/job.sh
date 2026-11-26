#!/usr/bin/env bash
set -euo pipefail
OUT="${1:?Run mancante}"
PY="${2:?Python mancante}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$OUT/mpl_cache"
exec 9>"$OUT/job.lock"
flock -n 9 || { echo 'Run gia in esecuzione: nessun risultato modificato'; exit 73; }
finish() {
  rc=$?
  if [[ $rc -eq 73 ]]; then exit "$rc"; fi
  if [[ $rc -ne 0 && "$(cat "$OUT/STATUS.txt" 2>/dev/null || true)" != needs_numerical_review ]]; then
    printf 'failed exit %s; leggere failure.json e log\n' "$rc" > "$OUT/STATUS.txt"
  fi
  tar -czf "$OUT/report_gigante_scaling.tar.gz.tmp" --exclude='report_gigante_scaling.tar.gz' --exclude='report_gigante_scaling.tar.gz.tmp' --exclude='code/engine/bin' --exclude='mpl_cache' --exclude='__pycache__' -C "$OUT" . && mv "$OUT/report_gigante_scaling.tar.gz.tmp" "$OUT/report_gigante_scaling.tar.gz" || true
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
cd "$OUT/code"
for script in ./*.sh ./hpc/*.sh; do bash -n "$script"; done
"$PY" verify_package.py
"$PY" -c 'import importlib.metadata as m,json,platform; print(json.dumps({"python":platform.python_version(),"packages":{k:m.version(k) for k in ["numpy","scipy","torch","zuko","matplotlib"]}},indent=2))' > "$OUT/environment.json"
"$PY" -m unittest discover -s tests -v
"$PY" experiment.py --inputs "$OUT/inputs" --out "$OUT" --workers 8
