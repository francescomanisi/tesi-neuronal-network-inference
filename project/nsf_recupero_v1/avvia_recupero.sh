#!/usr/bin/env bash
# Launcher del RECUPERO: nessun training, nessuna nuova simulazione.
#
# Sul nodo di login fa solo controlli in lettura (integrita del pacchetto, run
# esistente, piano e artefatti del target presenti, quanti task falliti hanno
# simulation_raw.pickle), copia il codice in una cartella NUOVA dentro il run
# (`code_recupero_<utc>`, il codice originale `code/` resta intatto) e sottomette
# UN job Slurm breve che rianalizza i task falliti e rigenera figure e rapporto
# in `<run>/recupero_v1`. Nessun file del run originale viene modificato.
#
# Uso: bash avvia_recupero.sh [CARTELLA_RUN]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
run="${1:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$run/ppc/ppc_plan.json" "$run/ppc/candidates" \
                "$run/target/target.json" "$run/target/analysis_options.pickle" \
                "$run/target/quality_summary.json" "$run/target/quality_profiles.npz" \
                "$run/target/reference_trace.npz"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required (cartella del run sbagliata?)" >&2
        exit 2
    fi
done

"$python_bin" - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
plan = json.loads((run / "ppc" / "ppc_plan.json").read_text(encoding="utf-8"))["items"]
failed, with_raw = [], []
for item in plan:
    folder = run / "ppc" / "candidates" / item["task"]
    try:
        state = json.loads((folder / "status.json").read_text(encoding="utf-8")).get("state")
    except (OSError, json.JSONDecodeError):
        state = "missing"
    if state == "simulation_error":
        failed.append(item["task"])
        if (folder / "simulation_raw.pickle").is_file():
            with_raw.append(item["task"])
print("Task nel piano: %d" % len(plan))
print("Task simulation_error: %d (%s)" % (len(failed), ", ".join(failed) or "-"))
print("  di cui con simulation_raw.pickle (rianalizzabili): %d" % len(with_raw))
missing = sorted(set(failed) - set(with_raw))
if missing:
    print("  NON rianalizzabili (raw assente): " + ", ".join(missing))
PY

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
code="$run/code_recupero_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=NSF6_recupero --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=2 --mem=16G --time=02:00:00 \
  --signal=B:USR1@300 --chdir="$run" \
  --output="$run/slurm_recupero_%j.out" --error="$run/slurm_recupero_%j.err" \
  "$code/lancio_recupero.slurm" "$run" "$code" "$project")"
job="${job%%;*}"

# Il registro del comando va nella cartella del RUN, non in "$code": il job
# verifica che "$code" contenga esattamente i file del manifest SHA256SUMS.
cat >"$run/LAUNCH_COMMAND_recupero_$stamp.txt" <<EOF
# Comando esatto eseguito dal launcher del recupero:
sbatch --parsable --job-name=NSF6_recupero --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=2 --mem=16G --time=02:00:00 \\
  --signal=B:USR1@300 --chdir=$run \\
  --output=$run/slurm_recupero_%j.out --error=$run/slurm_recupero_%j.err \\
  $code/lancio_recupero.slurm $run $code $project
# job recupero: $job
EOF

printf 'Job di recupero: %s\n' "$job"
printf 'Codice del recupero: %s\n' "$code"
printf 'Log: %s/slurm_recupero_%s.out\n' "$run" "$job"
printf 'A fine job scarica: %s/recupero_v1/nsf_recupero_da_condividere.tar.gz\n' "$run"
printf '(se recupero_v1 esisteva gia, la cartella nuova ha un suffisso: vedi il log)\n'
printf 'Stato: squeue -u fmanisi\n'
