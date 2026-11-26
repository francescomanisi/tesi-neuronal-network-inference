#!/usr/bin/env bash
# Launcher del round locale OAT attorno alla theta 0018 (<=199 task).
#
# Sul nodo di login: solo controlli in lettura, dry-plan sul piano reale, creazione
# della cartella NUOVA del run e copia immutabile del codice (SHA256SUMS + LF). Poi
# UN job Slurm che esegue gli unittest e lancia run_locale.py (pool reale, timeout
# per task, deadline globale, resume).
#
# Uso: bash avvia_round_locale.sh [PIANO_SORGENTE] [RUN_RIFERIMENTO] [RUN_MULTISEED]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
source_plan="${1:-$base/round_mirato/20261002T154651Z_round_mirato1/plan.json}"
reference_run="${2:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
multiseed_run="${3:-$base/verifica_multiseed/20261003T172326Z_multiseed}"
audit_run="${AUDIT_RUN:-$base/round_mirato_1b/20261003T155356Z_audit1b}"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
out_root="${OUT_ROOT:-$base/round_locale_0018}"
cpus="${CPUS:-4}"
hours="${HOURS:-6}"
budget="${TIME_BUDGET_HOURS:-5}"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$source_plan" "$prior" "$params" \
                "$multiseed_run/seed_pairs.json" \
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
if [ ! -e "$audit_run" ]; then
    echo "AVVISO: run di audit assente ($audit_run): registrato come non disponibile." >&2
fi

# Dry-plan in sola lettura: centro 0018, varianti OAT, semi e conteggi.
# Percorso LEGGERO: nessun unpickle del prior sul nodo di login (niente bootstrap
# AutoMIND/Brian); la verifica autorevole del prior la fa il job di calcolo.
"$python_bin" "$package_dir/dry_plan_locale.py" --source-plan "$source_plan" \
  --multiseed-run "$multiseed_run"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run="$out_root/${stamp}_locale0018"

# GUARDIA DI DISGIUNZIONE (prima di QUALUNQUE mutazione dell'output): percorsi
# reali, con symlink nei genitori risolti. Il run non puo' stare dentro (ne'
# contenere) piano, riferimento, multi-seme, audit, prior o parametri.
"$python_bin" "$package_dir/source_guard.py" --run "$run" \
  --read-only "$(dirname -- "$source_plan")" \
  --read-only "$reference_run" \
  --read-only "$multiseed_run" \
  --read-only "$(dirname -- "$prior")" \
  --read-only "$(dirname -- "$params")"
if [ -e "$audit_run" ]; then
  "$python_bin" "$package_dir/source_guard.py" --run "$run" \
    --read-only "$audit_run"
fi

mkdir -p -- "$run"
code="$run/code_locale0018_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=round_locale0018 --partition=ulow \
  --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem=24G --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_locale0018_%j.out" --error="$run/slurm_locale0018_%j.err" \
  "$code/lancio_round_locale.slurm" "$run" "$code" "$project" "$source_plan" \
  "$reference_run" "$prior" "$prior_sha" "$params" "$budget" "$multiseed_run" \
  "$audit_run")"
job="${job%%;*}"

cat >"$run/LAUNCH_COMMAND_locale0018_$stamp.txt" <<EOF
sbatch --parsable --job-name=round_locale0018 --partition=ulow \\
  --nodes=1 --ntasks=1 --cpus-per-task=$cpus --mem=24G --time=$hours:00:00 \\
  --signal=B:USR1@600 --chdir=$run \\
  --output=$run/slurm_locale0018_%j.out --error=$run/slurm_locale0018_%j.err \\
  $code/lancio_round_locale.slurm $run $code $project $source_plan \\
  $reference_run $prior $prior_sha $params $budget $multiseed_run $audit_run
# job: $job
EOF

printf 'Job round locale 0018: %s\n' "$job"
printf 'Log: %s/slurm_locale0018_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/report_round_locale0018_da_condividere.tar.gz\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
printf 'Comando di lancio salvato (riutilizzabile): %s/LAUNCH_COMMAND_locale0018_%s.txt\n' \
  "$run" "$stamp"
printf 'Ripresa dello STESSO run: bash %s/riprendi_round_locale.sh %s\n' \
  "$package_dir" "$run"
