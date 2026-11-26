#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
test -x /scratch1/fmanisi/tesi_automind/env_automind/bin/python
command -v sbatch >/dev/null
(cd "$pkg" && sha256sum -c SHA256SUMS)
mkdir -p "$base/allineamento_autori"
out="$(mktemp -d "$base/allineamento_autori/audit_XXXXXXXX")"
mkdir "$out/code"
cp "$pkg/audit.py" "$pkg/supervise.py" "$pkg/lancio.slurm" "$pkg/PROTOCOLLO.md" "$pkg/SHA256SUMS" "$out/code/"
job="$(sbatch --parsable --partition=ulow --job-name=AutoMIND_author_audit_v2 --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=00:20:00 --signal=B:USR1@60 --chdir="$out" --output="$out/slurm_%j.out" --error="$out/slurm_%j.err" "$out/code/lancio.slurm" "$out" "$base")"
printf 'Job: %s\nReport: %s/report_allineamento_autori.tar.gz\n' "$job" "$out"
