#!/usr/bin/env bash
# RIPRESA dello stesso run del round mirato v1 (nessun run nuovo).
#
# Uso: bash riprendi_round_mirato.sh <CARTELLA_RUN> [--recover-stale-lock]
#
# - non crea nessuna cartella e non scrive nulla nel run dal nodo di login
#   (il Python del job fa le verifiche di provenance e il lock);
# - legge il run di riferimento dal piano congelato (`plan.json`), cosi' non puo'
#   derivare verso un riferimento diverso;
# - `--recover-stale-lock` serve solo se il job precedente e' morto lasciando il
#   lock; i lock di un ALTRO host restano fail-closed.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
cpus="${CPUS:-8}"
hours="${HOURS:-24}"
budget="${TIME_BUDGET_HOURS:-21}"

run="${1:-}"
extra="${2:-}"
if [ -z "$run" ]; then
    echo "Uso: bash riprendi_round_mirato.sh <CARTELLA_RUN> [--recover-stale-lock]" >&2
    exit 2
fi
if [ ! -d "$run" ]; then
    echo "PREREQUISITO FALLITO: cartella del run inesistente: $run" >&2
    exit 2
fi
if [ ! -f "$run/plan.json" ]; then
    echo "PREREQUISITO FALLITO: $run non ha plan.json: non e' un run del round mirato" >&2
    exit 2
fi
command -v sbatch >/dev/null

code="$(ls -d "$run"/code_round_mirato_* 2>/dev/null | tail -n 1 || true)"
if [ -z "$code" ] || [ ! -f "$code/verifica_pacchetto.py" ]; then
    echo "PREREQUISITO FALLITO: nessuna copia del codice in $run/code_round_mirato_*" >&2
    exit 2
fi
"$python_bin" "$code/verifica_pacchetto.py" "$code"

# Il riferimento viene dal piano congelato, non da un default che puo' cambiare.
reference_run="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["reference_run"])' "$run/plan.json")"
if [ ! -d "$reference_run" ]; then
    echo "PREREQUISITO FALLITO: riferimento del piano inesistente: $reference_run" >&2
    exit 2
fi
for required in "$prior" "$params" "$reference_run/target/reference_trace.npz"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done

job="$(sbatch --parsable --job-name=round_mirato_job1 --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task="$cpus" --mem=40G --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$run" \
  --output="$run/slurm_round_%j.out" --error="$run/slurm_round_%j.err" \
  "$code/lancio_round_mirato.slurm" "$run" "$code" "$project" "$reference_run" \
  "$prior" "$prior_sha" "$params" "$budget" "$extra")"
job="${job%%;*}"

printf 'Ripresa del round mirato v1: %s\n' "$job"
printf '  run: %s\n' "$run"
printf '  riferimento (dal piano): %s\n' "$reference_run"
printf '  log: %s/slurm_round_%s.out\n' "$run" "$job"
printf '  archivio a fine job: %s/round_mirato_da_condividere.tar.gz\n' "$run"
printf '  stato: squeue -u fmanisi\n'
if [ -z "$extra" ]; then
    printf '  nota: se il job precedente e'"'"' morto lasciando il lock, rilancia con\n'
    printf '        --recover-stale-lock (i lock di altri host restano rifiutati).\n'
fi
