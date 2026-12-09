#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.3"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_VIMEO90K="/workspace/G/vimeo_90k/vimeo_septuplet"
DATA_VIMEO32="/workspace/G/vimeo_32/data/vimeo-32"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] Core Asymmetric Architecture Pipeline started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Edge: Light-DPB (57.31 GMACs full closed-loop, -77.29%, 0 hidden CloudDecoder)"
echo "  - Cloud: Multi-Frame WCA-4 + 6x NAFBlock @192ch QP-FiLM (416.07 GMACs)"
echo "  - Loss: Multi-Point KD (S1) -> DCVC-RT Dual YUV+RGB R-D (S2/S3)"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 1: Multi-Point KD Warmup (5 Epochs, seq_len=3, B=8, Peak VRAM ~4.6 GB)
echo "[${VER}] >>> Stage 1: Multi-Point KD Warmup (5 Ep, seq=3, Vimeo-90K)..."
$PY train_asymmetric.py \
  --stage 1 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --epochs 5 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 3 \
  --lr 2e-4 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 2: Joint End-to-End R-D (10 Epochs, seq_len=7, B=8, Dual YUV+RGB Loss, tau=1.2, Peak VRAM ~12.6 GB)
echo "[${VER}] >>> Stage 2: Joint R-D Fine-Tuning (10 Ep, seq=7, Dual YUV+RGB, tau=1.2, Vimeo-90K)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage1_best.pth" \
  --epochs 10 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 7 \
  --lr 1e-4 \
  --cloud_lr 2e-5 \
  --lambda_min 65.0 \
  --lambda_max 6500.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --temporal_tau 1.2 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 3: Long-Sequence Fine-Tuning (2 Epochs, seq_len=16, B=2 x grad_accum=4, Vimeo-32 21,361 clips, Peak VRAM ~8.5 GB)
echo "[${VER}] >>> Stage 3: Long-Sequence Fine-Tuning (2 Ep, seq=16, Vimeo-32)..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO32}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 2 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 16 \
  --lr 3e-5 \
  --cloud_lr 1e-5 \
  --lambda_min 65.0 \
  --lambda_max 6500.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --temporal_tau 1.1 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

# Archive training logs into version folder
cp -f "${SAVE_DIR}/${VER}_train_log_stage1.json" "${EXP_DIR}/${VER}_train_log_stage1.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# Automatic Multi-QP Kimono 1080p Benchmark & Visual Export
echo "[${VER}] >>> Running 4-QP Kimono 1080p Benchmark & Visual Export..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

# Auto-refresh Master Excel Registry
echo "[${VER}] >>> Updating Master Excel Registry..."
$PY experiments/update_registry.py

echo "======================================================================"
echo "[${VER}] Pipeline COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
