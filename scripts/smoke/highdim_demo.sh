#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-${DATASET_ROOT:-./dataset}}
LOCAL_DATASET_DIR=${LOCAL_DATASET_DIR:-./dataset}
SMOKE_ROWS=${SMOKE_ROWS:-2048}
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
PRED_LEN=${PRED_LEN:-12}

mkdir -p "${LOCAL_DATASET_DIR}/PEMS"

if [ ! -e "${LOCAL_DATASET_DIR}/PEMS/PEMS07.npz" ]; then
  ln -s "${BENCHMARK_ROOT}/PEMS/PEMS07.npz" "${LOCAL_DATASET_DIR}/PEMS/PEMS07.npz"
fi

"${PYTHON_BIN}" tools/create_pems_subset.py \
  --input "${LOCAL_DATASET_DIR}/PEMS/PEMS07.npz" \
  --output "${LOCAL_DATASET_DIR}/PEMS/PEMS07_smoke.npz" \
  --rows "${SMOKE_ROWS}"

ENC_IN=$("${PYTHON_BIN}" - "${LOCAL_DATASET_DIR}/PEMS/PEMS07_smoke.npz" <<'PY'
import numpy as np
import sys
blob = np.load(sys.argv[1], allow_pickle=True)
print(blob['data'].shape[1])
PY
)

"${PYTHON_BIN}" -u run.py \
  --is_training 1 \
  --model_id pems07_real_smoke \
  --model iTransformer \
  --data PEMS \
  --root_path "${LOCAL_DATASET_DIR}/PEMS" \
  --data_path PEMS07_smoke.npz \
  --features M \
  --seq_len "${SEQ_LEN}" \
  --label_len "${LABEL_LEN}" \
  --pred_len "${PRED_LEN}" \
  --enc_in "${ENC_IN}" \
  --dec_in "${ENC_IN}" \
  --c_out "${ENC_IN}" \
  --e_layers 3 \
  --d_model 64 \
  --d_ff 128 \
  --batch_size 8 \
  --train_epochs 1 \
  --patience 1 \
  --learning_rate 0.001 \
  --num_workers 0 \
  --use_gpu false \
  --use_norm 0 \
  --itr 1 \
  --des PEMS07HighDimSmoke
