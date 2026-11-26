#!/usr/bin/env bash
set -euo pipefail
MODE="$1";MODEL="$2";RUN="$3";N="${4:-512}";PY="$PWD/.venv/bin/python";OUT="$PWD/runs/$RUN"
exec 9>"$OUT/execution.lock"
flock -n 9 || { echo 'Run già in esecuzione'; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$OUT/mpl_cache"
[[ -f "$OUT/code/pipeline.py" ]] || { echo 'Snapshot assente'; exit 2; }
for SH in "$OUT/code/"*.sh "$OUT/code/hpc/"*.sh;do bash -n "$SH";done
"$PY" -m pip freeze > "$OUT/environment.txt"
printf '%s\n' running > "$OUT/STATUS.txt"
finish() {
  rc=$?
  if [[ $rc -eq 0 ]];then printf '%s\n' complete > "$OUT/STATUS.txt";else printf 'failed exit %s\n' "$rc" > "$OUT/STATUS.txt";fi
  tar -czf "$OUT/report_gigante_sbi.tar.gz" --exclude='report_gigante_sbi.tar.gz' --exclude='*/bin/zig*' -C "$OUT" . || true
  exit "$rc"
}
trap finish EXIT
cd "$OUT/code"
"$PY" pipeline.py build
"$PY" pipeline.py selftest
if [[ "$MODE" == numerics ]];then
  "$PY" pipeline.py numerics --config "configs/$MODEL.json" --out "$OUT/numerics" --workers 4
  "$PY" pipeline.py report --config "configs/$MODEL.json" --out "$OUT" --numerical "$OUT/numerics"
else
  "$PY" pipeline.py generate --config "configs/$MODEL.json" --out "$OUT/data" --n "$N" --workers 8
  # Same fixed test and validation circuits; only training size grows.
  for LIMIT in 128 256 512;do
    AVAILABLE=$("$PY" -c "import json;print(json.load(open('$OUT/data/manifest.json'))['split_counts']['train'])")
    if [[ "$AVAILABLE" -ge "$LIMIT" ]];then
      "$PY" pipeline.py train --config "configs/$MODEL.json" --data "$OUT/data" --out "$OUT/curve_$LIMIT" --limit-train "$LIMIT"
    fi
  done
  "$PY" pipeline.py train --config "configs/$MODEL.json" --data "$OUT/data" --out "$OUT/model"
  "$PY" pipeline.py validate --config "configs/$MODEL.json" --data "$OUT/data" --model "$OUT/model" --out "$OUT/review" --cases 64 --ppc 12
  "$PY" pipeline.py report --config "configs/$MODEL.json" --out "$OUT/review" --model "$OUT/model"
  "$PY" pipeline.py reference --config "configs/$MODEL.json" --model "$OUT/model" --out "$OUT/reference" --ppc 12
  printf '%s\n' '<meta charset="utf-8"><p><a href="review/APRI_QUI.html">Test sintetici e calibrazione</a></p><p><a href="reference/APRI_QUI.html">Punto motivante: osservazione e simulazioni</a></p>' > "$OUT/APRI_QUI.html"
fi
