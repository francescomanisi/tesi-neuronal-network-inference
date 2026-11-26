#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
if [ "$#" -ne 0 ]; then
  echo 'Questo lancio non richiede argomenti.' >&2
  exit 2
fi
command -v sbatch >/dev/null
bash -n "$package_dir/lancio_vicini_cv.slurm"
"$python_bin" -B "$package_dir/verifica_pacchetto.py" "$package_dir"
"$python_bin" -B "$package_dir/lancia_vicini_cv.py"
