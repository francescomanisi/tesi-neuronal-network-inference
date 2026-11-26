#!/usr/bin/env bash
# Launcher del ROUND MIRATO v1 — JOB 1 (dataset con tracce, NESSUN training).
#
# Sul nodo di login: solo controlli in lettura, creazione della cartella NUOVA del
# run sotto round_mirato/ e copia immutabile del codice (verificata con
# SHA256SUMS + terminatori LF). Poi UN job Slurm che risimula 1500 righe di
# training + 500 perturbazioni con `ppc_worker --drop-raw` tramite `pool_runner`
# (process pool reale, timeout per task, deadline globale, resume idempotente).
# Il job NON scrive nulla nel run di riferimento ne' nella cartella del codice.
#
# Uso: bash avvia_round_mirato.sh [CARTELLA_RUN_DI_RIFERIMENTO]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
reference_run="${1:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
out_root="$base/round_mirato"
cpus="${CPUS:-8}"
hours="${HOURS:-24}"
budget="${TIME_BUDGET_HOURS:-21}"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$prior" "$params" \
                "$reference_run/staged/train.npz" \
                "$reference_run/staged/validation.npz" \
                "$reference_run/staged/test.npz" \
                "$reference_run/target/spikes_seconds_200p1.pickle" \
                "$reference_run/target/analysis_options.pickle" \
                "$reference_run/target/target.json" \
                "$reference_run/target/quality_summary.json" \
                "$reference_run/target/quality_profiles.npz" \
                "$reference_run/target/reference_trace.npz"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run="$out_root/${stamp}_round_mirato1"
mkdir -p -- "$run"
code="$run/code_round_mirato_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=round_mirato_job1 --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task="$cpus" --mem=40G --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_round_%j.out" --error="$run/slurm_round_%j.err" \
  "$code/lancio_round_mirato.slurm" "$run" "$code" "$project" "$reference_run" \
  "$prior" "$prior_sha" "$params" "$budget")"
job="${job%%;*}"

# Il registro va nella cartella del RUN: il codice copiato resta immutabile.
cat >"$run/LAUNCH_COMMAND_round_$stamp.txt" <<EOF
sbatch --parsable --job-name=round_mirato_job1 --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=$cpus --mem=40G --time=$hours:00:00 \\
  --signal=B:USR1@600 --chdir=$run \\
  --output=$run/slurm_round_%j.out --error=$run/slurm_round_%j.err \\
  $code/lancio_round_mirato.slurm $run $code $project $reference_run $prior $prior_sha $params $budget
# job: $job
EOF

printf 'Job round mirato v1 (job 1): %s\n' "$job"
printf 'Log: %s/slurm_round_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/round_mirato_da_condividere.tar.gz\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
