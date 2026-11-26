#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python="$project/env_automind/bin/python"
options="$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o/target/analysis_options.pickle"
rats="$base/nuovi_dati_i23252"
for required in "$python" "$options" "$rats"; do
  test -e "$required" || { echo "PREREQUISITO FALLITO: manca $required" >&2; exit 2; }
done
ls "$base"/fattibilita_riaddestramento/*/B_simulazioni >/dev/null 2>&1 || { echo "Mancano le simulazioni del job 145246" >&2; exit 2; }
"$python" -B "$package/verifica.py"
mkdir -p "$base/verifica_v42"
out="$(mktemp -d "$base/verifica_v42/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --mem=48G --time=12:00:00 --chdir="$out" --job-name=v42_verif \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/lancio.slurm" "$out" "$base" "$options" "$rats" "$project")"
printf 'Job: %s\nCartella: %s\nScarica a fine job: %s/report_verifica_v42.tar.gz\n' "$job" "$out" "$out"
