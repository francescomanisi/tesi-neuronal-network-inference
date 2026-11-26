#!/usr/bin/env bash
set -euo pipefail
OUT="${1:?Run mancante}"
PY="${2:?Python mancante}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$OUT/mpl_cache"
exec 9>"$OUT/job.lock"
flock -n 9 || { echo 'Run gia attivo'; exit 73; }
finish() {
  rc=$?
  if [[ $rc -ne 0 ]]; then
    printf 'failed exit %s; leggere failure.json e log Slurm\n' "$rc" > "$OUT/STATUS.txt"
    "$PY" "$OUT/code/report_pilot.py" --out "$OUT" --failure || true
  fi
  # Write outside the archived directory: creating the archive inside OUT changes
  # its mtime during tar and can leave a valid but unmoved .tmp report.
  ARCHIVE=$(mktemp "$(dirname "$OUT")/.pilota_report_XXXXXX.tar.gz")
  if tar -czf "$ARCHIVE" --exclude='report_gigante_pilota_reale.tar.gz' --exclude='report_gigante_pilota_reale.tar.gz.tmp' --exclude='code/engine/bin' --exclude='mpl_cache' --exclude='__pycache__' -C "$OUT" .; then
    mv "$ARCHIVE" "$OUT/report_gigante_pilota_reale.tar.gz"
    printf 'Report pronto: %s/report_gigante_pilota_reale.tar.gz\n' "$OUT"
  else
    printf 'Creazione archivio fallita; file locali conservati in %s\n' "$OUT" >&2
    [[ $rc -ne 0 ]] || rc=1
  fi
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
cd "$OUT/code"
"$PY" verify_package.py
"$PY" -c 'import importlib.metadata as m,json,platform; print(json.dumps({"python":platform.python_version(),"packages":{k:m.version(k) for k in ["numpy","scipy","torch","zuko","matplotlib"]}},indent=2))' > "$OUT/environment.json"
"$PY" -m unittest discover -s tests -v
"$PY" run_pilot.py --out "$OUT" --workers 4
