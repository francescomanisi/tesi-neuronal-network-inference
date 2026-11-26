#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
exec "$PY" -B -u "$ROOT/diagnostic.py" launch
