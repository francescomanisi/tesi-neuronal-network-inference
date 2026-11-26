#!/usr/bin/env bash
# Launcher dell'ESPLORAZIONE DELLA MORFOLOGIA: nessun training.
#
# Parte 1 usa solo gli spike gia salvati del PPC; parte 2 risimula 40 righe del
# training (28 parametri + loro semi) con la stessa catena del PPC. Sul nodo di
# login solo controlli in lettura e la copia del codice in una cartella NUOVA del
# run (`code_esplorazione_<utc>`); poi UN job Slurm che scrive in
# `<run>/esplorazione_morfologia_v1`.
#
# Uso: bash avvia_esplorazione.sh [CARTELLA_RUN]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
run="${1:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$prior" "$params" "$run/staged/train.npz" "$run/staged/validation.npz" \
                "$run/staged/test.npz" "$run/target/spikes_seconds_200p1.pickle" \
                "$run/target/analysis_options.pickle" "$run/target/target.json" \
                "$run/target/quality_summary.json" "$run/target/quality_profiles.npz" \
                "$run/target/reference_trace.npz" "$run/ppc/ppc_plan.json"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
code="$run/code_esplorazione_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=NSF6_morfologia --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=08:00:00 \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_morfologia_%j.out" --error="$run/slurm_morfologia_%j.err" \
  "$code/lancio_esplorazione.slurm" "$run" "$code" "$project" "$prior" "$prior_sha" \
  "$params")"
job="${job%%;*}"

# Il registro va nella cartella del RUN: il job verifica che "$code" contenga
# esattamente i file del manifest SHA256SUMS.
cat >"$run/LAUNCH_COMMAND_morfologia_$stamp.txt" <<EOF
sbatch --parsable --job-name=NSF6_morfologia --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=08:00:00 \\
  --signal=B:USR1@600 --chdir=$run \\
  --output=$run/slurm_morfologia_%j.out --error=$run/slurm_morfologia_%j.err \\
  $code/lancio_esplorazione.slurm $run $code $project $prior $prior_sha $params
# job: $job
EOF

printf 'Job di esplorazione della morfologia: %s\n' "$job"
printf 'Log: %s/slurm_morfologia_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/esplorazione_morfologia_v1/esplorazione_da_condividere.tar.gz\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
