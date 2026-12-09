#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.2.1"
PREV_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.2/Asymmetric_DCVC-RT_v.2_stage2_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_DIR="/workspace/G/vimeo_90k/vimeo_septuplet"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] Chroma-Balanced + Lambda-Calibrated Fine-Tuning started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Resuming from: ${PREV_CKPT}"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Copy v.2 Stage 1 log so training_curves plot renders cleanly
cp -f "./checkpoints/Asymmetric_DCVC-RT_v.2/Asymmetric_DCVC-RT_v.2_train_log_stage1.json" \
      "${SAVE_DIR}/${VER}_train_log_stage1.json"

# Stage 2 Fine-Tuning (5 Epochs, seq_len=7, YUV 2:1:1 balanced chroma, calibrated lambda [55, 5000], tau=1.2)
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_DIR}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${PREV_CKPT}" \
  --epochs 5 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 7 \
  --lr 3e-5 \
  --cloud_lr 1e-5 \
  --lambda_min 55.0 \
  --lambda_max 5000.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode feature \
  --refine_channels 128 \
  --refine_blocks 4 \
  --unfreeze_cloud \
  --yuv_weights 2 1 1 \
  --temporal_tau 1.2 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Archive training logs
cp -f "${SAVE_DIR}/${VER}_train_log_stage1.json" "${EXP_DIR}/${VER}_train_log_stage1.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"

# Automatic Multi-QP Kimono 1080p Benchmark & Visual Export
echo "[${VER}] >>> Running 4-QP Kimono 1080p Benchmark & Visual Export..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

# Auto-refresh Master Excel Registry
echo "[${VER}] >>> Updating Master Excel Registry..."
$PY experiments/update_registry.py

echo "======================================================================"
echo "[${VER}] Pipeline COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
