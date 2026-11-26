#!/usr/bin/env bash
# Launcher del Job 1B — AUDIT delle tracce GIA' SALVATE (nessuna simulazione).
#
# Sul nodo di login: solo controlli in lettura, creazione di una cartella NUOVA
# sotto round_mirato_1b/ e copia immutabile del codice (verificata con SHA256SUMS
# + terminatori LF). Poi UN job Slurm che verifica il pacchetto, esegue gli
# unittest e lancia l'audit (streaming per task, nessun carico NumPy sui dati sul
# login). Il job NON scrive nulla nel run mirato ne' nel run di riferimento.
#
# Uso: bash avvia_audit_1b.sh [RUN_MIRATO] [RUN_RIFERIMENTO]
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base=/scratch1/fmanisi/automind_sara_test
project=/scratch1/fmanisi/tesi_automind
python_bin="$project/env_automind/bin/python"
round_run="${1:-$base/round_mirato/20261002T154651Z_round_mirato1}"
reference_run="${2:-$base/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o}"
out_root="${OUT_ROOT:-$base/round_mirato_1b}"
cpus="${CPUS:-2}"
hours="${HOURS:-2}"
mem="${MEM:-16G}"
deadline="${DEADLINE_MINUTES:-90}"
prior_summary="${PRIOR_SUMMARY:-$round_run/round_mirato_summary.json}"

command -v sbatch >/dev/null
"$python_bin" "$package_dir/verifica_pacchetto.py" "$package_dir"

for required in "$round_run/plan.json" \
                "$round_run/reference_features.json" \
                "$round_run/run_status.json" \
                "$reference_run/target/reference_trace.npz" \
                "$reference_run/target/target.json" \
                "$reference_run/target/quality_summary.json"; do
    if [ ! -e "$required" ]; then
        echo "PREREQUISITO FALLITO: manca $required" >&2
        exit 2
    fi
done
if [ ! -e "$round_run/manifest_paths.json" ]; then
    echo "AVVISO: $round_run/manifest_paths.json assente: nessun hash delle tracce" \
         "verificabile, l'audit lo dichiarera' senza hash." >&2
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="$out_root/${stamp}_audit1b"
mkdir -p -- "$out"
code="$out/code_audit_1b_$stamp"
mkdir -- "$code"
cp -- "$package_dir"/*.py "$package_dir"/*.md "$package_dir"/*.json "$package_dir"/*.sh \
  "$package_dir"/*.slurm "$package_dir"/SHA256SUMS "$code/"
"$python_bin" "$code/verifica_pacchetto.py" "$code"

job="$(sbatch --parsable --job-name=round_mirato_1b --partition=ulow --nodes=1 \
  --ntasks=1 --cpus-per-task="$cpus" --mem="$mem" --time="$hours:00:00" \
  --signal=B:USR1@600 --chdir="$out" \
  --output="$out/slurm_audit_%j.out" --error="$out/slurm_audit_%j.err" \
  "$code/lancio_audit_1b.slurm" "$out" "$code" "$project" "$round_run" \
  "$reference_run" "$deadline" "$prior_summary")"
job="${job%%;*}"

cat >"$out/LAUNCH_COMMAND_audit_$stamp.txt" <<EOF
sbatch --parsable --job-name=round_mirato_1b --partition=ulow --nodes=1 \\
  --ntasks=1 --cpus-per-task=$cpus --mem=$mem --time=$hours:00:00 \\
  --signal=B:USR1@600 --chdir=$out \\
  --output=$out/slurm_audit_%j.out --error=$out/slurm_audit_%j.err \\
  $code/lancio_audit_1b.slurm $out $code $project $round_run $reference_run $deadline $prior_summary
# job: $job
EOF

printf 'Job round mirato 1B (audit tracce salvate): %s\n' "$job"
printf 'Log: %s/slurm_audit_%s.out\n' "$out" "$job"
printf 'A fine job scarica: %s/report_1b_da_condividere.tar.gz\n' "$out"
printf 'Stato: squeue -u fmanisi\n'
