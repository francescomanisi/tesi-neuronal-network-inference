#!/bin/bash
#SBATCH --job-name=export_raster
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=export_raster_%j.out
# Usa lo stesso ambiente Python dei job AutoMIND precedenti (serve brian2 per leggere i pickle e numpy).
set -euo pipefail
cd "$(dirname "$0")"
python export_raster.py elenco.json risultati
tar czf export_raster_risultati.tar.gz risultati export_raster_*.out 2>/dev/null || tar czf export_raster_risultati.tar.gz risultati
echo "Fatto: scarica export_raster_risultati.tar.gz"
