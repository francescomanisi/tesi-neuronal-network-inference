#!/usr/bin/env bash
set -euo pipefail
out="$1"
base="$2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
finish() {
    rc=$?
    trap - EXIT
    set +e
    printf '%s\n' "$rc" > "$out/exit_code.txt"
    mkdir -p "$out/log_snapshot"
    cp "$out"/slurm_*.out "$out"/slurm_*.err "$out/log_snapshot/" 2>/dev/null
    items=(code exit_code.txt log_snapshot)
    for name in audit.json LEGGIMI.txt; do
        if [[ -f "$out/$name" ]]; then items+=("$name"); fi
    done
    tar -czf "$out/report_allineamento_autori.tar.gz" -C "$out" "${items[@]}"
    archive_rc=$?
    if (( archive_rc != 0 )); then exit "$archive_rc"; fi
    exit "$rc"
}
trap finish EXIT
/scratch1/fmanisi/tesi_automind/env_automind/bin/python "$out/code/audit.py" --base "$base" --repo /scratch1/fmanisi/tesi_automind/automind --out "$out"
