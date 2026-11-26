#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python="$project/env_automind/bin/python"
test -x "$python" || { echo "PREREQUISITO FALLITO: manca $python" >&2; exit 2; }
n=$(ls "$base"/fattibilita_riaddestramento/*/B_simulazioni/*/simulation_raw.pickle 2>/dev/null | wc -l)
test "$n" -gt 0 || { echo "PREREQUISITO FALLITO: nessuna simulazione del job 145246 in $base/fattibilita_riaddestramento" >&2; exit 2; }
echo "Simulazioni del training trovate: $n"
"$python" -B "$package/verifica.py"
mkdir -p "$base/ampiezza_feature"
out="$(mktemp -d "$base/ampiezza_feature/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=16 \
  --mem=32G --time=04:00:00 --chdir="$out" --job-name=ampiezza \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/lancio.slurm" "$out" "$base" "$project")"
printf 'Job: %s\nCartella: %s\nScarica a fine job: %s/report_ampiezza_feature.tar.gz\n' "$job" "$out" "$out"
