#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
parent="$base/burst_onset_sensitivity"
mkdir -p -- "$parent"
run=$(mktemp -d "$parent/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
"$python" -B "$pkg/run_audit.py" --base "$base" --out "$run/inventory" --inventory-only "$@"
if [[ ! -f "$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/reference_trace.npz" ]]; then
    printf 'Traccia storica di riferimento assente. Inventario: %s/inventory/inventory.json\n' "$run"
    exit 2
fi
job=$(sbatch --parsable --partition=ulow --cpus-per-task=1 --mem=4G --time=04:00:00 \
    --job-name=burst_onset --output="$run/slurm_%j.log" \
    "$pkg/analisi.slurm" "$pkg" "$base" "$run" "$@")
printf 'Job: %s\nCartella: %s\nReport da scaricare: %s/report_burst_onset.tar.gz\n' "$job" "$run" "$run"
