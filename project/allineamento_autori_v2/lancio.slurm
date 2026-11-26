#!/usr/bin/env bash
set -euo pipefail
out="$1"
base="$2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
child=''
interrupted=0
on_signal() {
    interrupted=1
    if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap on_signal USR1 TERM INT
finish() {
    rc=$?
    trap - EXIT
    set +e
    if (( interrupted )); then rc=124; fi
    if (( rc == 0 )); then
        # Success requires the supervisor's completed result, not just the trap status.
        if [[ ! -f "$out/exit_code.txt" ]] || [[ "$(cat "$out/exit_code.txt")" != 0 ]]; then rc=1; fi
    fi
    printf '%s\n' "$rc" > "$out/exit_code.txt"
    mkdir -p "$out/log_snapshot"
    cp "$out"/slurm_*.out "$out"/slurm_*.err "$out/log_snapshot/" 2>/dev/null
    items=(code exit_code.txt log_snapshot)
    for name in audit.json LEGGIMI.txt phases; do
        if [[ -e "$out/$name" ]]; then items+=("$name"); fi
    done
    tar -czf "$out/report_allineamento_autori.tar.gz" -C "$out" "${items[@]}"
    archive_rc=$?
    if (( archive_rc != 0 )); then exit "$archive_rc"; fi
    exit "$rc"
}
trap finish EXIT
set +e
/scratch1/fmanisi/tesi_automind/env_automind/bin/python -u "$out/code/supervise.py" --base "$base" --repo /scratch1/fmanisi/tesi_automind/automind --out "$out" &
child=$!
wait "$child"
rc=$?
if (( interrupted )); then
    wait "$child"
    rc=124
fi
exit "$rc"
