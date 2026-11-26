#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec /scratch1/fmanisi/tesi_automind/env_automind/bin/python -B "$ROOT/resume.py" launch
