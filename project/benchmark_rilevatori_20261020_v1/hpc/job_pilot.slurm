#!/usr/bin/env bash
#SBATCH --job-name=bench_pilot
#SBATCH --partition=ulow
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
set -euo pipefail

: "${BUNDLE_ROOT:?BUNDLE_ROOT is required}"
: "${RUN_DIR:?RUN_DIR is required}"
: "${PYTHON_BIN:?PYTHON_BIN is required}"
test -d "$BUNDLE_ROOT"
test -d "$RUN_DIR"
exec >> "$RUN_DIR/job.log" 2>&1

finish() {
    rc=$?
    trap - EXIT
    echo "$rc" > "$RUN_DIR/exit_code.txt"
    tmp_archive="${RUN_DIR}.report.tmp.tar.gz"
    if tar --exclude='./report_benchmark_rilevatori.tar.gz' -czf "$tmp_archive" -C "$RUN_DIR" .; then
        mv "$tmp_archive" "$RUN_DIR/report_benchmark_rilevatori.tar.gz" || rc=3
    else
        echo "Archive creation failed" >&2
        if [ "$rc" -eq 0 ]; then
            rc=3
        fi
    fi
    echo "$rc" > "$RUN_DIR/exit_code.txt"
    echo "exit_code=$rc"
    echo "report=$RUN_DIR/report_benchmark_rilevatori.tar.gz"
    exit "$rc"
}
trap finish EXIT

echo "job_id=${SLURM_JOB_ID:-unknown}"
echo "run_dir=$RUN_DIR"
echo "bundle=$BUNDLE_ROOT"
echo "python=$PYTHON_BIN"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

"$PYTHON_BIN" "$BUNDLE_ROOT/project/benchmark_rilevatori_20261020_v1/hpc/verify_bundle.py" "$BUNDLE_ROOT"
"$PYTHON_BIN" "$BUNDLE_ROOT/project/benchmark_rilevatori_20261020_v1/hpc/pilot_main.py" \
    --bundle "$BUNDLE_ROOT" \
    --out "$RUN_DIR" \
    --workers 4 \
    --mk1 "/scratch1/fmanisi/automind_sara_test/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
