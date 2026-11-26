#!/usr/bin/env bash
#SBATCH --job-name=studio_a11
#SBATCH --partition=ulow
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
test -d "$RUN_DIR"
exec >> "$RUN_DIR/job.log" 2>&1

finish() {
    rc=$?
    trap - EXIT
    echo "$rc" > "$RUN_DIR/exit_code.txt"
    tmp_archive="${RUN_DIR}.report.tmp.tar.gz"
    if tar -czf "$tmp_archive" -C "$RUN_DIR" .; then
        mv "$tmp_archive" "$RUN_DIR/report_a11_replay.tar.gz" || rc=3
    else
        echo "Archive creation failed" >&2
        if [ "$rc" -eq 0 ]; then rc=3; fi
    fi
    echo "exit_code=$rc"
    echo "report=$RUN_DIR/report_a11_replay.tar.gz"
    exit "$rc"
}
trap finish EXIT

echo "job_id=${SLURM_JOB_ID:-unknown}"
echo "run_dir=$RUN_DIR"
echo "python=$PYTHON_BIN"
echo "bundle=$BUNDLE_ROOT"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export VECLIB_MAXIMUM_THREADS="$OMP_NUM_THREADS"

"$PYTHON_BIN" "$BUNDLE_ROOT/project/studio_rumore_burst_v1/hpc/verify_bundle.py" "$BUNDLE_ROOT"

RAW="/scratch1/fmanisi/automind_sara_test/fattibilita_riaddestramento/20261014T143132Z_mQROmL/B_simulazioni/riga_0900705/simulation_raw.pickle"
"$PYTHON_BIN" "$BUNDLE_ROOT/project/studio_rumore_burst_v1/hpc/replay_a11.py" \
    --raw "$RAW" \
    --out "$RUN_DIR/result" \
    --thresholds "$BUNDLE_ROOT/outputs/studio_rumore_burst_v1/HPC_THRESHOLDS.json"
