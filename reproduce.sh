#!/usr/bin/env bash
# Recompute the tables of the report from the stored predictions and flight logs (CPU, numpy only).
# Use another interpreter with:  PYTHON=/path/to/python bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 KMP_DUPLICATE_LIB_OK=TRUE
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3 python; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then echo "No Python with numpy was found. Install env/requirements.txt or set PYTHON." >&2; exit 2; fi
exec "$PY" reproduce_tables.py "$@"
