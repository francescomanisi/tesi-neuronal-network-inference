#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${1:-/scratch1/fmanisi/tesi_automind/env_automind/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
BUNDLE="$(cd "$PROJECT/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-/scratch1/fmanisi/automind_sara_test/benchmark_rilevatori_runs}"

if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch non trovato: eseguire sul login node Slurm." >&2
    exit 2
fi
if [ ! -x "$PYTHON_BIN" ]; then
    echo "Python non eseguibile: $PYTHON_BIN" >&2
    exit 2
fi

"$PYTHON_BIN" "$HERE/verify_bundle.py" "$BUNDLE"

mkdir -p "$RUN_ROOT"
RUN_DIR="$(mktemp -d "$RUN_ROOT/bench_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
SNAPSHOT="$RUN_DIR/bundle"
mkdir -p "$SNAPSHOT"
cp -a "$BUNDLE/." "$SNAPSHOT/"
"$PYTHON_BIN" "$SNAPSHOT/project/benchmark_rilevatori_20261020_v1/hpc/verify_bundle.py" "$SNAPSHOT"

JOB_ID="$(sbatch --parsable \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export=ALL,BUNDLE_ROOT="$SNAPSHOT",RUN_DIR="$RUN_DIR",PYTHON_BIN="$PYTHON_BIN" \
    "$SNAPSHOT/project/benchmark_rilevatori_20261020_v1/hpc/job_pilot.slurm")"

echo "job_id=$JOB_ID"
echo "run_dir=$RUN_DIR"
echo "report=$RUN_DIR/report_benchmark_rilevatori.tar.gz"
