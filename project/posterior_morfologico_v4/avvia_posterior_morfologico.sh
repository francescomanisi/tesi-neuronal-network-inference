#!/usr/bin/env bash
# Launcher: preflight leggero sul nodo di login, poi un solo job Slurm.
# Nessun addestramento sul nodo di login; nessuna installazione; nessun download.
#
# Tempi (v2): il job chiede 6 ore e riceve un segnale di anticipo Slurm
# (B:USR1) 900 secondi prima del limite. Il pipeline riserva gli stessi 900 s a
# finalizzazione e report, si ferma al confine di stadio e non puo' uscire con
# exit code 0 se lo stato resta incompleto.
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
# Prior fornito dal progetto: il file e il suo hash documentato sono vincolanti.
prior="$base/demo2_data/5065886_prior.pickle"
prior_sha="a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"
"$python_bin" "$package_dir/preflight_posterior.py" --base "$base" --package "$package_dir" \
  --prior "$prior" --prior-sha256 "$prior_sha"

mkdir -p -- "$base/posterior_morfologico"
run="$(mktemp -d "$base/posterior_morfologico/morfologico_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -- "$run/code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$run/code/"

response="$(sbatch --parsable --job-name=AutoMIND_PostMorfologico --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task=2 --mem=16G --time=06:00:00 \
  --signal=B:USR1@900 --chdir="$run" \
  --output="$run/slurm_%j.out" --error="$run/slurm_%j.err" \
  "$run/code/lancio_posterior_morfologico.slurm" "$run" "$base" "$project" "$prior" "$prior_sha")"
job="${response%%;*}"
cat >"$run/LAUNCH_COMMAND.txt" <<EOF
# Comando esatto eseguito dal launcher (base e prior noti):
sbatch --parsable --job-name=AutoMIND_PostMorfologico --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=2 --mem=16G --time=06:00:00 \\
  --signal=B:USR1@900 --chdir=$run \\
  --output=$run/slurm_%j.out --error=$run/slurm_%j.err \\
  $run/code/lancio_posterior_morfologico.slurm $run $base $project $prior $prior_sha
# base: $base
# prior: $prior
# prior sha256: $prior_sha
# job id: $job
EOF
"$python_bin" - "$run" "$job" "$prior" "$prior_sha" <<'PY'
from pathlib import Path
import sys, json
(Path(sys.argv[1]) / 'submission.json').write_text(json.dumps({
    'job_id': sys.argv[2], 'run_dir': sys.argv[1], 'partition': 'ulow',
    'cpus': 2, 'memory': '16G', 'time_limit': '06:00:00',
    'prior': sys.argv[3], 'prior_sha256': sys.argv[4],
    'new_simulations': 0, 'official_posterior_overwritten': False,
    'exploratory_training_label': 'esplicito: provenienza training non certificata',
}, indent=2) + '\n')
PY
printf 'Job: %s\nCartella: %s\nReport: %s/report_posterior_morfologico_da_condividere.tar.gz\n' \
  "$job" "$run" "$run"
printf 'PPC esplorativo (stadio separato, opzionale): bash %s/avvia_ppc_morfologico.sh %s\n' \
  "$package_dir" "$run"
