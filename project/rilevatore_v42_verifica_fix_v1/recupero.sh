#!/usr/bin/env bash
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
source_run="${1:-$base/verifica_v42/20261015T133454Z_2Rde55}"
for name in S_results.json S_selection.json S_failures.json R_recordings.json R_windows.json; do
  test -f "$source_run/$name" || { printf 'Manca %s/%s\n' "$source_run" "$name" >&2; exit 2; }
done
test -x "$python" || { printf 'Python non disponibile: %s\n' "$python" >&2; exit 2; }
"$python" -B "$package/verifica.py"
mkdir -p "$base/verifica_v42_recupero"
out="$(mktemp -d "$base/verifica_v42_recupero/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$out/code"
cp "$package"/* "$out/code/"
job="$(sbatch --parsable --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=4G --time=00:15:00 --chdir="$out" --job-name=v42_recup \
  --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" \
  "$out/code/recupero.slurm" "$out" "$source_run" "$python")"
printf 'Job: %s\nSorgente conservata: %s\nOutput: %s\nScarica: %s/report_verifica_v42_fix.tar.gz\n' "$job" "$source_run" "$out" "$out"
