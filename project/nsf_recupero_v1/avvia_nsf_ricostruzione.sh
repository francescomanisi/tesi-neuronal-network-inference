#!/usr/bin/env bash
# Launcher unico: preflight sul nodo di login, poi DUE job Slurm concatenati.
#
#   job A (ulow, 8 CPU, 40 GB, 12 h): selftest -> staging -> target ->
#     campionamento del controllo ufficiale -> addestramento NSF6 -> campioni NSF6
#   job B (ulow, 8 CPU, 40 GB, 12 h, dipendente da A): PPC 20x3x2 + figure
#
# Nessun addestramento sul nodo di login, nessuna installazione, nessun download,
# nessuna scrittura sul posterior ufficiale. Un solo comando manuale.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"

prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
posterior="$base/demo2_data/5065886_posterior.pickle"
posterior_sha="021f355a23ffec7631f782ba30f4642d273dd66c6af0f19749526e696902277d"
params="$base/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
reference="$base/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2/target/spikes_seconds.pickle"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
"$python_bin" "$package_dir/preflight_nsf.py" --base "$base" --package "$package_dir" \
  --prior "$prior" --prior-sha256 "$prior_sha" \
  --official-posterior "$posterior" --official-posterior-sha256 "$posterior_sha" \
  --params "$params" --reference "$reference"

mkdir -p -- "$base/nsf_ricostruzione"
run="$(mktemp -d "$base/nsf_ricostruzione/nsf_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"

job_train="$(sbatch --parsable --job-name=NSF6_train --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=12:00:00 \
  --signal=B:USR1@900 --chdir="$run" \
  --output="$run/slurm_train_%j.out" --error="$run/slurm_train_%j.err" \
  "$run/code/lancio_train_nsf.slurm" "$run" "$base" "$project" "$prior" "$prior_sha" \
  "$posterior" "$posterior_sha" "$params" "$reference")"
job_train="${job_train%%;*}"

job_ppc="$(sbatch --parsable --job-name=NSF6_ppc --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=12:00:00 \
  --dependency=afterok:"$job_train" --kill-on-invalid-dep=yes --signal=B:USR1@900 --chdir="$run" \
  --output="$run/slurm_ppc_%j.out" --error="$run/slurm_ppc_%j.err" \
  "$run/code/lancio_ppc_nsf.slurm" "$run" "$base" "$project" "$prior" "$prior_sha" \
  "$params")"
job_ppc="${job_ppc%%;*}"

cat >"$run/LAUNCH_COMMAND.txt" <<EOF
# Comandi esatti eseguiti dal launcher (base, prior e posterior noti):
sbatch --parsable --job-name=NSF6_train --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=12:00:00 \\
  --signal=B:USR1@900 --chdir=$run \\
  --output=$run/slurm_train_%j.out --error=$run/slurm_train_%j.err \\
  $run/code/lancio_train_nsf.slurm $run $base $project $prior $prior_sha \\
  $posterior $posterior_sha $params $reference
sbatch --parsable --job-name=NSF6_ppc --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=8 --mem=40G --time=12:00:00 \\
  --dependency=afterok:$job_train --kill-on-invalid-dep=yes --signal=B:USR1@900 --chdir=$run \\
  --output=$run/slurm_ppc_%j.out --error=$run/slurm_ppc_%j.err \\
  $run/code/lancio_ppc_nsf.slurm $run $base $project $prior $prior_sha $params
# base: $base
# prior: $prior ($prior_sha)
# posterior ufficiale: $posterior ($posterior_sha)
# dizionario di analisi: $params
# riferimento: $reference
# job fase 1: $job_train
# job fase 2: $job_ppc (dipendente da afterok:$job_train)
EOF

"$python_bin" - "$run" "$job_train" "$job_ppc" "$prior" "$prior_sha" "$posterior" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1], 'submission.json').write_text(json.dumps({
    'job_train': sys.argv[2], 'job_ppc': sys.argv[3], 'run_dir': sys.argv[1],
    'partition': 'ulow', 'cpus': 8, 'memory': '40G', 'time_limit': '12:00:00',
    'dependencies': {'ppc': 'afterok:' + sys.argv[2]},
    'prior': sys.argv[4], 'prior_sha256': sys.argv[5],
    'official_posterior': sys.argv[6],
    'official_posterior_overwritten': False,
    'fresh_training_not_fine_tuning': True,
}, indent=2) + '\n', encoding='utf-8')
PY

printf 'Job fase 1 (training + campioni): %s\n' "$job_train"
printf 'Job fase 2 (PPC 120 simulazioni, dipendente): %s\n' "$job_ppc"
printf 'Cartella del run: %s\n' "$run"
printf 'Report leggero fase 1: %s/nsf_ricostruzione_da_condividere.tar.gz\n' "$run"
printf 'Report leggero fase 2: %s/nsf_ricostruzione_da_condividere.tar.gz (aggiornato dopo il PPC)\n' "$run"
printf 'Stato: squeue -u fmanisi\n'
