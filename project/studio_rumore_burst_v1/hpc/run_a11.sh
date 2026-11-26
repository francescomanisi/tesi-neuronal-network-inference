#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${1:-/scratch1/fmanisi/tesi_automind/env_automind/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
BUNDLE="$(cd "$PROJECT/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-/scratch1/fmanisi/automind_sara_test/studio_rumore_burst_v1_runs}"

if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch not found; this launcher must run on the Slurm login node." >&2
    exit 2
fi

"$PYTHON_BIN" "$HERE/verify_bundle.py" "$BUNDLE"

mkdir -p "$RUN_ROOT"
RUN_DIR="$(mktemp -d "$RUN_ROOT/a11_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
SNAPSHOT="$RUN_DIR/bundle"
mkdir -p "$SNAPSHOT/project" "$SNAPSHOT/outputs/studio_rumore_burst_v1"
cp -a "$PROJECT" "$SNAPSHOT/project/studio_rumore_burst_v1"
cp "$BUNDLE/outputs/studio_rumore_burst_v1/SOURCE_MANIFEST.json" \
    "$BUNDLE/outputs/studio_rumore_burst_v1/HPC_THRESHOLDS.json" \
    "$SNAPSHOT/outputs/studio_rumore_burst_v1/"
"$PYTHON_BIN" "$SNAPSHOT/project/studio_rumore_burst_v1/hpc/verify_bundle.py" "$SNAPSHOT"

JOB_ID="$(sbatch --parsable \
    --output="$RUN_DIR/slurm-%j.out" --error="$RUN_DIR/slurm-%j.err" \
    --export=ALL,BUNDLE_ROOT="$SNAPSHOT",RUN_DIR="$RUN_DIR",PYTHON_BIN="$PYTHON_BIN" \
    "$SNAPSHOT/project/studio_rumore_burst_v1/hpc/job_a11.slurm")"

echo "job_id=$JOB_ID"
echo "run_dir=$RUN_DIR"
echo "report=$RUN_DIR/report_a11_replay.tar.gz"
