#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
run="${1:-/scratch1/fmanisi/automind_sara_test/posterior_morfologico/morfologico_20260929T122626Z_S2d7r2}"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
params=/scratch1/fmanisi/automind_sara_test/demo2_data/5065886_MK1_params_dict_analysis_updated.pickle
command -v sbatch >/dev/null
"$python" "$pkg/verifica_pacchetto.py" "$pkg"
"$python" "$pkg/prepare_ppc.py" "$run" "$params" --check-only
mkdir -p /scratch1/fmanisi/automind_sara_test/ppc_morfologico
out="$(mktemp -d /scratch1/fmanisi/automind_sara_test/ppc_morfologico/ppc_XXXXXXXX)"
mkdir "$out/code"
cp "$pkg"/*.py "$pkg"/*.json "$pkg"/*.sh "$pkg"/*.slurm "$pkg"/*.md "$pkg/SHA256SUMS" "$out/code/"
"$python" "$out/code/prepare_ppc.py" "$run" "$params" --out "$out"
job="$(sbatch --parsable --job-name=AutoMIND_PPC_4vs6 --partition=ulow --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=40G --time=02:00:00 --chdir="$out" --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" "$out/code/lancio.slurm" "$run" "$out" "$params")"
printf 'Job: %s\nCartella: %s\nReport da scaricare: %s/report_ppc_morfologico_da_condividere.tar.gz\n' "$job" "$out" "$out"
