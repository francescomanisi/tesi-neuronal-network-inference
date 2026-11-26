#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python="$project/env_automind/bin/python"
run="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
for required in "$python" "$prior" "$params" "$run/staged/train.npz" "$run/staged/validation.npz" \
                "$run/staged/test.npz" "$run/target/analysis_options.pickle" "$run/target/target.json"; do
  test -e "$required" || { echo "PREREQUISITO FALLITO: manca $required" >&2; exit 2; }
done
"$python" -B "$package/verifica.py"
mkdir -p "$base/fattibilita_riaddestramento"
out="$(mktemp -d "$base/fattibilita_riaddestramento/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --mem=48G --time=12:00:00 --chdir="$out" --job-name=fatt_v41 \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/lancio.slurm" "$out" "$base" "$run" "$prior" "$prior_sha" "$params" "$project")"
printf 'Job: %s\nCartella: %s\nScarica a fine job: %s/report_fattibilita_riaddestramento.tar.gz\n' "$job" "$out" "$out"
