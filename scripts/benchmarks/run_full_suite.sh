#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
DATASET_ROOT=${DATASET_ROOT:-}

ARGS=(--python-bin "${PYTHON_BIN}")
if [ -n "${DATASET_ROOT}" ]; then
  ARGS+=(--dataset-root "${DATASET_ROOT}")
fi

"${PYTHON_BIN}" tools/run_benchmark_suite.py "${ARGS[@]}" "$@"
"${PYTHON_BIN}" tools/generate_results_tables.py
