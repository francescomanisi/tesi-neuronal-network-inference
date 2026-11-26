#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
source_run="$base/round_mirato/20261002T154651Z_round_mirato1"
reference="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
prior="$base/demo2_data/5065886_prior.pickle"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
export PYTHONDONTWRITEBYTECODE=1
for path in "$source_run/plan.json" "$reference/target/target.json" "$prior" "$params" "$python"; do
  test -f "$path" || { echo "Manca: $path" >&2; exit 2; }
done
if [ "$#" -eq 0 ]; then
  (cd "$package" && "$python" -B -c 'from pipeline import verify_package; verify_package()')
  mkdir -p "$base/posterior_4plus3"
  run="$(mktemp -d "$base/posterior_4plus3/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
  mkdir "$run/code"
  cp -a "$package/." "$run/code/"
else
  run="$(realpath -- "$1")"
  case "$run" in "$base"/posterior_4plus3/*) ;; *) echo 'Run di ripresa fuori cartella attesa'; exit 2;; esac
  test -f "$run/inputs.json" || { echo 'inputs.json assente'; exit 2; }
  test ! -f "$run/RUNNING.lock" || { echo 'Lock presente: verificare prima che il vecchio job sia terminato'; exit 2; }
  (cd "$run/code" && "$python" -B -c 'from pipeline import verify_package; verify_package()')
fi
job="$(sbatch --parsable --partition=ulow --job-name=posterior4p3 --cpus-per-task=4 --mem=24G --time=06:00:00 \
  --signal=B:USR1@180 --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio.slurm" "$run" "$source_run" "$reference" "$prior" "$params")"
printf 'Job: %s\nCartella: %s\nReport atteso: %s/report_posterior_4plus3_da_condividere.tar.gz\n' "$job" "$run" "$run"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
