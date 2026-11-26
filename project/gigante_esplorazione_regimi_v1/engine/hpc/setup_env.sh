#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
BASE="${PYTHON_BASE:-/scratch1/fmanisi/tesi_automind/env_automind/bin/python}"
if [[ ! -x "$BASE" ]]; then BASE="$(command -v python3)"; fi
"$BASE" verify_package.py
"$BASE" -m venv --system-site-packages .venv
.venv/bin/python -c 'import torch; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,2)' || .venv/bin/python -m pip install 'torch>=2.2' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'numpy>=1.26' 'scipy>=1.11' 'matplotlib>=3.8' 'zuko==1.6.0'
.venv/bin/python -m pip freeze > environment_hpc.txt
printf '%s\n' 'Ambiente isolato pronto. Per il controllo numerico: bash avvia_verifica.sh ringing4'
