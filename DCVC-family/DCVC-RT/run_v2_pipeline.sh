#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.2"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_DIR="/workspace/G/vimeo_90k/vimeo_septuplet"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] Pipeline started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 1: Latent KD Warmup (5 Epochs, seq_len=3, CloudDecoder frozen)
echo "[${VER}] >>> Starting Stage 1 (Latent KD Warmup, 5 Ep, seq_len=3)..."
$PY train_asymmetric.py \
  --stage 1 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_DIR}" \
  --save_dir "${SAVE_DIR}" \
  --epochs 5 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 3 \
  --lr 2e-4 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode feature \
  --refine_channels 128 \
  --refine_blocks 4 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 2: Joint End-to-End R-D Fine-Tuning (12 Epochs, seq_len=7, YUV 6:1:1, tau=1.2, Unfrozen Cloud)
echo "[${VER}] >>> Starting Stage 2 (Joint R-D, 12 Ep, seq_len=7, YUV 6:1:1, tau=1.2, unfreeze_cloud)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_DIR}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage1_best.pth" \
  --epochs 12 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 7 \
  --lr 1e-4 \
  --cloud_lr 2e-5 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode feature \
  --refine_channels 128 \
  --refine_blocks 4 \
  --unfreeze_cloud \
  --yuv611_loss \
  --temporal_tau 1.2 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Archive Stage 1 & Stage 2 training logs into version folder
cp -f "${SAVE_DIR}/${VER}_train_log_stage1.json" "${EXP_DIR}/${VER}_train_log_stage1.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"

# Automatic Multi-QP Kimono 1080p Benchmark & Visual Generation (version-named)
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
