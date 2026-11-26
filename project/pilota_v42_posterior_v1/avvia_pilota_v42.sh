#!/usr/bin/env bash
# Launcher unico: preflight sul nodo di login, poi UN solo job Slurm.
#
#   bash avvia_pilota_v42.sh                 # crea un nuovo run
#   bash avvia_pilota_v42.sh --new           # forza una cartella nuova
#   bash avvia_pilota_v42.sh --b-run /path   # indica il run B (default: censimento)
#
# Nessuna installazione, nessun download, nessuna modifica ai dati esistenti.
# La cartella del run viene creata sotto $base e NON viene mai cancellata: una
# ripresa aggiunge lavoro nella stessa identita del run.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
nsf_run="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
options="$nsf_run/target/analysis_options.pickle"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
run_root="$base/pilota_v42_posterior"
pointer="$run_root/LATEST_RUN.txt"
mode=new
b_run=""
explicit_run=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --new) mode=new ;;
    --resume) mode=resume ;;
    --b-run) b_run="${2:?--b-run richiede un percorso}"; shift ;;
    --run) explicit_run="${2:?--run richiede un percorso}"; shift ;;
    --base) base="$2"; shift ;;
    --python) python_bin="$2"; shift ;;
    *) printf 'Argomento non riconosciuto: %s\n' "$1" >&2; exit 2 ;;
  esac
  shift
done

command -v sbatch >/dev/null
test -x "$python_bin" || { printf 'PREREQUISITO: python assente: %s\n' "$python_bin" >&2; exit 2; }

preflight_args=(--base "$base" --package "$package_dir" --nsf-run "$nsf_run" \
  --prior "$prior" --prior-sha256 "$prior_sha" --mk1-options "$params" --nsf-options "$options")
if [ -n "$b_run" ]; then
  preflight_args+=(--b-run "$b_run")
fi
"$python_bin" -B "$package_dir/preflight_pilota.py" "${preflight_args[@]}"
"$python_bin" -B "$package_dir/verifica_pacchetto.py" "$package_dir"

mkdir -p -- "$run_root"
run="$explicit_run"
if [ -z "$run" ]; then
  if [ "$mode" = resume ] && [ -s "$pointer" ]; then
    candidate="$(cat "$pointer")"
    state="$("$python_bin" -B - "$candidate" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]) / "run_status.json"
print(json.loads(path.read_text()).get("state") if path.is_file() else "assente")
PY
)"
    if [ "$state" != "completed_for_review" ]; then
      run="$candidate"
      printf 'Ripresa del run esistente (%s): %s\n' "$state" "$run"
    fi
  fi
  if [ -z "$run" ]; then
    run="$(mktemp -d "$run_root/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
    printf '%s\n' "$run" > "$pointer"
    printf 'Nuovo run: %s\n' "$run"
  fi
fi

if [ -s "$run/LAUNCH_JOB_ID.txt" ]; then
  previous_job="$(cat "$run/LAUNCH_JOB_ID.txt")"
  if [ -n "$(squeue -h -j "$previous_job" 2>/dev/null)" ]; then
    printf 'Run gia in coda/in esecuzione: %s\n' "$previous_job" >&2
    exit 75
  fi
fi
"$python_bin" -B "$package_dir/launch_snapshot.py" "$package_dir" "$run"
printf '%s\n' "$run" > "$pointer"

job="$(sbatch --parsable --job-name=pilota_v42 --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=8 --mem=48G --time=12:00:00 \
  --signal=B:USR1@1800 --chdir="$run" \
  --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio_pilota_v42.slurm" "$run" "$base" "$project" "$nsf_run" \
  "$options" "$params" "$prior" "$prior_sha" "$b_run")"
job="${job%%;*}"
printf '%s\n' "$job" > "$run/LAUNCH_JOB_ID.txt"

cat >"$run/LAUNCH_COMMAND.txt" <<EOF
# Comando esatto eseguito dal launcher:
sbatch --parsable --job-name=pilota_v42 --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=8 --mem=48G --time=12:00:00 \\
  --signal=B:USR1@1800 --chdir=$run \\
  --output=$run/slurm_%j.out --error=$run/slurm_%j.err \\
  $run/code/lancio_pilota_v42.slurm $run $base $project $nsf_run \\
  $options $params $prior $prior_sha $b_run
# base: $base
# python: $python_bin
# run NSF (piscina QC e opzioni): $nsf_run
# dizionario MK1: $params
# prior: $prior ($prior_sha)
# run B: ${b_run:-(censimento automatico)}
# job: $job
EOF

printf 'Job: %s\nCartella del run: %s\n' "$job" "$run"
printf 'Stato: squeue -u %s\n' "$(whoami)"
printf 'Ripresa: bash avvia_pilota_v42.sh --resume   (stessa cartella)\n'
printf 'A fine job scaricare: %s/report_pilota_v42_posterior.tar.gz\n' "$run"
