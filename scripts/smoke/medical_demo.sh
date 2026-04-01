#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
ROOT_PATH=${ROOT_PATH:-./data/smoke_physionet2012}
WINDOW_PATH=${WINDOW_PATH:-physionet2012_p12_smoke_windows.npz}

mkdir -p "${ROOT_PATH}"

"${PYTHON_BIN}" tools/prepare_physionet2012_forecasting.py \
  --root-dir "${ROOT_PATH}" \
  --output "${ROOT_PATH}/${WINDOW_PATH}" \
  --seq-len 24 \
  --label-len 12 \
  --pred-len 12 \
  --stride 2 \
  --fill-method ffill_zero \
  --split-id 1 \
  --max-patients 192

ENC_IN=$("${PYTHON_BIN}" - "${ROOT_PATH}/${WINDOW_PATH}" <<'PY'
import numpy as np
import sys
blob = np.load(sys.argv[1], allow_pickle=True)
print(blob['x_train'].shape[-1])
PY
)

"${PYTHON_BIN}" -u run.py \
  --is_training 1 \
  --model_id smoke_medical_demo \
  --model iTransformer \
  --data window_npz \
  --root_path "${ROOT_PATH}" \
  --data_path "${WINDOW_PATH}" \
  --features M \
  --seq_len 24 \
  --label_len 12 \
  --pred_len 12 \
  --enc_in "${ENC_IN}" \
  --dec_in "${ENC_IN}" \
  --c_out "${ENC_IN}" \
  --e_layers 2 \
  --d_model 64 \
  --d_ff 128 \
  --batch_size 16 \
  --train_epochs 1 \
  --patience 1 \
  --learning_rate 0.001 \
  --num_workers 0 \
  --use_gpu false \
  --itr 1 \
  --des PhysioNet2012Smoke
