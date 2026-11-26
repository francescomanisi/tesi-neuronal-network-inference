#!/usr/bin/env bash
# Avvia l'inventario UTSA: controlli in sola lettura sul login, poi UN job Slurm.
# Uso: bash avvia_inventario.sh [CARTELLA_DATI]
set -euo pipefail
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
data_root="${1:-$base/dati_.dat_nuovi}"
models="$base/demo2_data"
export PYTHONDONTWRITEBYTECODE=1
for path in "$python" "$models/5065886_posterior.pickle" \
            "$models/5065886_MK1_params_dict_analysis_updated.pickle"; do
  test -f "$path" || { echo "PREREQUISITO FALLITO: manca $path" >&2; exit 2; }
done
test -d "$data_root" || { echo "PREREQUISITO FALLITO: manca $data_root" >&2; exit 2; }
n_dat="$(find "$data_root" -type d -name '*.dat' | wc -l)"
test "$n_dat" -gt 0 || { echo "PREREQUISITO FALLITO: nessuna cartella .dat in $data_root" >&2; exit 2; }
(cd "$package" && "$python" -B verifica_pacchetto.py "$package")
mkdir -p "$base/inventario_utsa"
run="$(mktemp -d "$base/inventario_utsa/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir "$run/code"
cp -a "$package/." "$run/code/"
job="$(sbatch --parsable --partition=ulow --job-name=inventario_utsa --cpus-per-task=2 \
  --mem=24G --time=03:00:00 --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio_inventario.slurm" "$run" "$data_root" "$models")"
printf '%s\n' "$job" > "$run/slurm_job_id.txt"
printf 'Cartelle .dat trovate: %s\nJob: %s\nCartella: %s\n' "$n_dat" "$job" "$run"
printf 'A fine job scarica: %s/report_inventario_utsa_da_condividere.tar.gz\n' "$run"
