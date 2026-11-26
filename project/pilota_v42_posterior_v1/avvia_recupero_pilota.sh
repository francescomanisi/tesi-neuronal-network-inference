#!/usr/bin/env bash
# Crea un nuovo run riusando coorte e fit completati del job146231.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
source_run="$base/pilota_v42_posterior/20261017T005543Z_US3Wht"
if [ "$#" -gt 0 ]; then
  printf 'Questo recupero non richiede argomenti.\n' >&2
  exit 2
fi
command -v sbatch >/dev/null
command -v squeue >/dev/null
"$python_bin" -B "$package_dir/verifica_pacchetto.py" "$package_dir"
if [ -s "$source_run/LAUNCH_JOB_ID.txt" ]; then
  source_job="$(cat "$source_run/LAUNCH_JOB_ID.txt")"
  active="$(squeue -h -u "$(whoami)" -o '%A')"
  for job_id in $active; do
    if [ "$job_id" = "$source_job" ]; then
      printf 'Il job sorgente e ancora attivo: %s\n' "$source_job" >&2
      exit 75
    fi
  done
fi
"$python_bin" -B "$package_dir/recover_sampling.py" --source "$source_run"
run_root="$base/pilota_v42_posterior"
mkdir -p -- "$run_root"
run="$(mktemp -d "$run_root/$(date -u +%Y%m%dT%H%M%SZ)_recupero_XXXXXX")"
"$python_bin" -B "$package_dir/recover_sampling.py" --source "$source_run" --output "$run"
bash "$package_dir/avvia_pilota_v42.sh" --run "$run"
