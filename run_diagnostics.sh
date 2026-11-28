#!/usr/bin/env bash
# One command: CPU tests, hardware, CUDA, Blender (if installed), real image benchmark, one consolidated report.
# Output: reports/diagnostics.json (+ per-step reports/*.json). Nothing is marked successful unless it ran and was measured.
cd "$(dirname "$0")"
[ -x .venv/bin/python ] && PY=.venv/bin/python || PY=python3
exec "$PY" scripts/run_diagnostics.py "$@"
