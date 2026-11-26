#!/usr/bin/env bash
# Launcher della VERIFICA MULTI-SEME (33 task: 3 configurazioni x 10 semi nuovi + 1 replay).
#
# Sul nodo di login: solo controlli in lettura, dry-plan sul piano reale, creazione
# della cartella NUOVA del run sotto verifica_multiseed/ e copia immutabile del
# codice (verificata con SHA256SUMS + terminatori LF). Poi UN job Slurm che esegue
# gli unittest e lancia run_multiseed.py (pool reale, timeout, deadline, resume).
# Il job NON scrive nel piano, nel riferimento ne' nel run di audit.
#
# Uso: bash avvia_verifica_multiseed.sh [PIANO_SORGENTE] [RUN_RIFERIMENTO]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
source_plan="${1:-$base/round_mirato/20261002T154651Z_round_mirato1/plan.json}"
reference_run="${2:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
audit_run="${AUDIT_RUN:-$base/round_mirato_1b/20261003T155356Z_audit1b}"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
out_root="${OUT_ROOT:-$base/verifica_multiseed}"
cpus="${CPUS:-4}"
hours="${HOURS:-6}"
budget="${TIME_BUDGET_HOURS:-5}"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$source_plan" "$prior" "$params" \
                "$reference_run/target/target.json" \
                "$reference_run/target/analysis_options.pickle" \
                "$reference_run/target/reference_trace.npz" \
                "$reference_run/target/quality_summary.json" \
                "$reference_run/target/quality_profiles.npz" \
                "$reference_run/target/spikes_seconds_200p1.pickle" \
                "$reference_run/staged/train.npz" \
                "$reference_run/staged/validation.npz" \
                "$reference_run/staged/test.npz"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done
source_run="$(dirname -- "$source_plan")"
for replay_file in "$source_run/features" "$source_run/tasks"; do
    if [ ! -e "$replay_file" ]; then
        echo "AVVISO: $replay_file assente: il confronto replay vs originale usera'" \
             "il ripiego disponibile e lo dichiara." >&2
    fi
done
if [ ! -e "$audit_run" ]; then
    echo "AVVISO: run di audit assente ($audit_run): registrato come non disponibile." >&2
fi

# Dry-plan in sola lettura: verifica le 3 configurazioni per ID esatto e i 33 task.
"$python_bin" "$package_dir/dry_plan.py" --source-plan "$source_plan"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run="$out_root/${stamp}_multiseed"
mkdir -p -- "$run"
code="$run/code_multiseed_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=verifica_multiseed --partition=ulow \
  --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem=24G --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_multiseed_%j.out" --error="$run/slurm_multiseed_%j.err" \
  "$code/lancio_verifica_multiseed.slurm" "$run" "$code" "$project" "$source_plan" \
  "$reference_run" "$prior" "$prior_sha" "$params" "$budget" "$audit_run")"
job="${job%%;*}"

cat >"$run/LAUNCH_COMMAND_multiseed_$stamp.txt" <<EOF
sbatch --parsable --job-name=verifica_multiseed --partition=ulow \\
  --nodes=1 --ntasks=1 --cpus-per-task=$cpus --mem=24G --time=$hours:00:00 \\
  --signal=B:USR1@600 --chdir=$run \\
  --output=$run/slurm_multiseed_%j.out --error=$run/slurm_multiseed_%j.err \\
  $code/lancio_verifica_multiseed.slurm $run $code $project $source_plan \\
  $reference_run $prior $prior_sha $params $budget $audit_run
# job: $job
EOF

printf 'Job verifica multi-seme: %s\n' "$job"
printf 'Log: %s/slurm_multiseed_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/report_multiseed_da_condividere.tar.gz\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
printf 'Comando di lancio salvato (riutilizzabile): %s/LAUNCH_COMMAND_multiseed_%s.txt\n' "$run" "$stamp"
printf 'Ripresa dello STESSO run: bash %s/riprendi_verifica_multiseed.sh %s\n' \
  "$package_dir" "$run"
