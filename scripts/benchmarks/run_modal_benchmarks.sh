#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
DATASET_ROOT=${DATASET_ROOT:-"${REPO_ROOT}/dataset"}

modal run tools/modal_benchmark_suite.py \
  --dataset-root "${DATASET_ROOT}" \
  "$@"
