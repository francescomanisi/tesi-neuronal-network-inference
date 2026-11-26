#!/usr/bin/env bash
# Launcher della VERIFICA DELLO SPETTRO: nessun training, nessuna simulazione.
#
# Sul nodo di login fa solo controlli in lettura, copia il codice in una
# cartella NUOVA del run (`code_verifica_spettro_<utc>`) e sottomette UN job
# Slurm che scrive i risultati in `<run>/verifica_spettro_v1`.
#
# Uso: bash avvia_verifica_spettro.sh [CARTELLA_RUN]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
run="${1:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
training_zip="$base/training.zip"
member="training/MK1_summary_training_all.csv"
csv_bytes=7814423537

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$training_zip" "$run/staged/train.npz" "$run/staged/validation.npz" \
                "$run/staged/test.npz" "$run/target/spikes_seconds_200p1.pickle" \
                "$run/target/analysis_options.pickle" "$run/target/target.json" \
                "$run/ppc/ppc_plan.json"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
code="$run/code_verifica_spettro_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=NSF6_spettro --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00 \
  --signal=B:USR1@300 --chdir="$run" \
  --output="$run/slurm_spettro_%j.out" --error="$run/slurm_spettro_%j.err" \
  "$code/lancio_verifica_spettro.slurm" "$run" "$code" "$project" "$training_zip" \
  "$member" "$csv_bytes")"
job="${job%%;*}"

# Il registro va nella cartella del RUN: il job verifica che "$code" contenga
# esattamente i file del manifest SHA256SUMS.
cat >"$run/LAUNCH_COMMAND_spettro_$stamp.txt" <<EOF
sbatch --parsable --job-name=NSF6_spettro --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00 \\
  --signal=B:USR1@300 --chdir=$run \\
  --output=$run/slurm_spettro_%j.out --error=$run/slurm_spettro_%j.err \\
  $code/lancio_verifica_spettro.slurm $run $code $project $training_zip $member $csv_bytes
# job: $job
EOF

printf 'Job di verifica dello spettro: %s\n' "$job"
printf 'Log: %s/slurm_spettro_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/verifica_spettro_v1/verifica_spettro_da_condividere.tar.gz\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
