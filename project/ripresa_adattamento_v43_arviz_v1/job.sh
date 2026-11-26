#!/usr/bin/env bash
set -euo pipefail
ROOT=$1
WORK=$2
PY=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
exec "$PY" -B -u "$ROOT/recover.py" execute --work "$WORK"
