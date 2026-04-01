#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}

"${PYTHON_BIN}" tools/generate_results_tables.py "$@"
