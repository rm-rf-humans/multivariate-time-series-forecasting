#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_NAME=${MODEL_NAME:-iTransformer}
ROOT_PATH=${ROOT_PATH:-./data/physionet2012}
WINDOW_PATH=${WINDOW_PATH:-physionet2012_p12_windows.npz}
SEQ_LEN=${SEQ_LEN:-48}
LABEL_LEN=${LABEL_LEN:-24}
PRED_LEN=${PRED_LEN:-24}
USE_GPU=${USE_GPU:-false}
GPU_ID=${GPU_ID:-0}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-16}
LEARNING_RATE=${LEARNING_RATE:-0.001}
NUM_WORKERS=${NUM_WORKERS:-0}
E_LAYERS=${E_LAYERS:-3}
D_MODEL=${D_MODEL:-256}
D_FF=${D_FF:-512}
SEED=${SEED:-2023}
SPLIT_ID=${SPLIT_ID:-1}

mkdir -p "${ROOT_PATH}"

if [ ! -f "${ROOT_PATH}/${WINDOW_PATH}" ]; then
  "${PYTHON_BIN}" tools/prepare_physionet2012_forecasting.py \
    --root-dir "${ROOT_PATH}" \
    --output "${ROOT_PATH}/${WINDOW_PATH}" \
    --seq-len "${SEQ_LEN}" \
    --label-len "${LABEL_LEN}" \
    --pred-len "${PRED_LEN}" \
    --stride 1 \
    --fill-method ffill_zero \
    --split-id "${SPLIT_ID}"
fi

ENC_IN=$("${PYTHON_BIN}" - "${ROOT_PATH}/${WINDOW_PATH}" <<'PY'
import numpy as np
import sys
blob = np.load(sys.argv[1], allow_pickle=True)
print(blob['x_train'].shape[-1])
PY
)

"${PYTHON_BIN}" -u run.py \
  --is_training 1 \
  --model_id "medical_records_${SEQ_LEN}_${PRED_LEN}" \
  --model "${MODEL_NAME}" \
  --data window_npz \
  --root_path "${ROOT_PATH}" \
  --data_path "${WINDOW_PATH}" \
  --features M \
  --seq_len "${SEQ_LEN}" \
  --label_len "${LABEL_LEN}" \
  --pred_len "${PRED_LEN}" \
  --enc_in "${ENC_IN}" \
  --dec_in "${ENC_IN}" \
  --c_out "${ENC_IN}" \
  --e_layers "${E_LAYERS}" \
  --d_model "${D_MODEL}" \
  --d_ff "${D_FF}" \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --train_epochs "${TRAIN_EPOCHS}" \
  --num_workers "${NUM_WORKERS}" \
  --use_gpu "${USE_GPU}" \
  --gpu "${GPU_ID}" \
  --seed "${SEED}" \
  --itr 1 \
  --des 'PhysioNet2012'
