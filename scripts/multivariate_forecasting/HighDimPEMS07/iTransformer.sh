#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_NAME=${MODEL_NAME:-iTransformer}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-${DATASET_ROOT:-./dataset}}
ROOT_PATH=${ROOT_PATH:-./dataset/PEMS}
DATA_PATH=${DATA_PATH:-PEMS07.npz}
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
PRED_LEN=${PRED_LEN:-12}
USE_GPU=${USE_GPU:-false}
GPU_ID=${GPU_ID:-0}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-32}
LEARNING_RATE=${LEARNING_RATE:-0.001}
NUM_WORKERS=${NUM_WORKERS:-0}
SEED=${SEED:-2023}

mkdir -p "${ROOT_PATH}"

if [ ! -e "${ROOT_PATH}/${DATA_PATH}" ]; then
  SOURCE_PATH="${BENCHMARK_ROOT}/PEMS/${DATA_PATH}"
  if [ "${SOURCE_PATH}" = "${ROOT_PATH}/${DATA_PATH}" ] || [ ! -e "${SOURCE_PATH}" ]; then
    echo "Missing ${DATA_PATH}. Set DATASET_ROOT or BENCHMARK_ROOT to the benchmark bundle root." >&2
    exit 1
  fi
  ln -s "${SOURCE_PATH}" "${ROOT_PATH}/${DATA_PATH}"
fi

"${PYTHON_BIN}" -u run.py \
  --is_training 1 \
  --model_id "PEMS07_highdim_${SEQ_LEN}_${PRED_LEN}" \
  --model "${MODEL_NAME}" \
  --data PEMS \
  --root_path "${ROOT_PATH}" \
  --data_path "${DATA_PATH}" \
  --features M \
  --seq_len "${SEQ_LEN}" \
  --label_len "${LABEL_LEN}" \
  --pred_len "${PRED_LEN}" \
  --enc_in 883 \
  --dec_in 883 \
  --c_out 883 \
  --e_layers 2 \
  --d_model 512 \
  --d_ff 512 \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --train_epochs "${TRAIN_EPOCHS}" \
  --num_workers "${NUM_WORKERS}" \
  --use_gpu "${USE_GPU}" \
  --gpu "${GPU_ID}" \
  --use_norm 0 \
  --seed "${SEED}" \
  --itr 1 \
  --des 'PEMS07HighDim'
