#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_run=/scratch1/fmanisi/automind_sara_test/posterior_csv_altezza_v42/20261020T185155Z_4qwtgh0r
bash "$package_dir/avvia_confronto.sh" --reuse-trained "$source_run"
