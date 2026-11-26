#!/usr/bin/env bash
# Stadio separato e opzionale: ricontrollo predittivo (simulazione dei campioni).
# Uso: bash avvia_ppc_morfologico.sh CARTELLA_DEL_RUN_COMPLETATO
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
run="${1:?Serve la cartella del run completato}"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
# Il run principale deve essere completato: nessun PPC su un run parziale.
"$python_bin" - "$run" <<'PY'
from pathlib import Path
import json, sys
run = Path(sys.argv[1])
status = json.loads((run / 'run_status.json').read_text())
if status.get('state') != 'completed_for_review':
    raise SystemExit('Run non completato (stato ' + str(status.get('state')) + '): PPC non lanciato.')
print('Run completato: ' + str(status.get('exit_code')))
PY
for required in target/target.json target/analysis_options.pickle target/pop_rates.pickle \
                target/burst_stats.pickle target/quality_profiles.npz target/quality_summary.json; do
  test -f "$run/$required"
done
test -f "$params"
for model in "$run"/models/posterior_*/; do
  name="$(basename "$model")"
  test -f "$run/samples/$name/${name}_samples_physical.csv"
  test -f "$model/posterior.pickle"
  test -f "$model/density_estimator.pickle"
  # Preflight leggero: nessuna simulazione, nessun import AutoMIND obbligatorio qui.
  "$python_bin" "$package_dir/simulate_ppc.py" \
    --samples "$run/samples/$name/${name}_samples_physical.csv" \
    --model-dir "$model" --target-dir "$run/target" --params "$params" \
    --out "$run/ppc/$name" --preflight >/dev/null
done

mkdir -p -- "$run/ppc"
cp -- "$package_dir"/*.py "$package_dir"/*.json "$package_dir"/SHA256SUMS "$run/code/"
response="$(sbatch --parsable --job-name=AutoMIND_PPC_Morfologico --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=20 --mem=40G --time=02:00:00 --chdir="$run" \
  --output="$run/slurm_ppc_%j.out" --error="$run/slurm_ppc_%j.err" \
  "$package_dir/lancio_ppc_morfologico.slurm" "$run" "$base" "$project" "$params")"
job="${response%%;*}"
printf 'Job PPC: %s\nCartella: %s\nReport: %s/ppc/ppc_report.json\n' "$job" "$run" "$run"
