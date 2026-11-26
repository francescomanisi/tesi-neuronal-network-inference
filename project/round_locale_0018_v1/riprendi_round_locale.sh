#!/usr/bin/env bash
# RIPRESA dello stesso run del round locale 0018 (nessun run nuovo).
#
# Uso: bash riprendi_round_locale.sh <CARTELLA_RUN> [--recover-stale-lock]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
cpus="${CPUS:-4}"
hours="${HOURS:-6}"
budget="${TIME_BUDGET_HOURS:-5}"

run="${1:-}"
extra="${2:-}"
if [ -z "$run" ] || [ ! -f "$run/plan.json" ]; then
    echo "Uso: bash riprendi_round_locale.sh <CARTELLA_RUN> [--recover-stale-lock]" >&2
    exit 2
fi
command -v sbatch >/dev/null
code="$(ls -d "$run"/code_locale0018_* 2>/dev/null | tail -n 1 || true)"
if [ -z "$code" ] || [ ! -f "$code/verifica_pacchetto.py" ]; then
    echo "PREREQUISITO FALLITO: nessuna copia del codice in $run/code_locale0018_*" >&2
    exit 2
fi
"$python_bin" "$code/verifica_pacchetto.py" "$code"

source_plan="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_plan"])' "$run/plan.json")"
reference_run="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["reference_run"])' "$run/plan.json")"
multiseed_run="$("$python_bin" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("multiseed_run") or "")' "$run/plan.json")"
audit_run="$("$python_bin" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("audit_run") or "")' "$run/plan.json")"
for required in "$source_plan" "$prior" "$params" "$reference_run/target/target.json" \
                "$reference_run/staged/train.npz"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done

job="$(sbatch --parsable --job-name=round_locale0018 --partition=ulow \
  --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem=24G --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_locale0018_%j.out" --error="$run/slurm_locale0018_%j.err" \
  "$code/lancio_round_locale.slurm" "$run" "$code" "$project" "$source_plan" \
  "$reference_run" "$prior" "$prior_sha" "$params" "$budget" "$multiseed_run" \
  "$audit_run" "$extra")"
job="${job%%;*}"
printf 'Ripresa round locale 0018: %s\n' "$job"
printf '  run: %s\n' "$run"
printf '  archivio a fine job: %s/report_round_locale0018_da_condividere.tar.gz\n' "$run"
