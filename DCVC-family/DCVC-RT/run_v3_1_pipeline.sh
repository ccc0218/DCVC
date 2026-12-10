#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.3.1"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_VIMEO90K="/workspace/G/vimeo_90k/vimeo_septuplet"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] Compression-Recovery Light-DPB + WCA-4 Pipeline started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Edge FULL Closed-Loop: 75.11 GMACs (-70.23%, 4.51 TFLOPS@30fps, <21 TOPS Xavier NX)"
echo "  - LightUpdater: 3x DSC + QP-Modulated q_light_dec | FE part1: 3x DSC + spatial ctx_t_proj"
echo "  - Cloud: Multi-Frame WCA-4 + 6x NAFBlock @192ch QP-FiLM (416.07 GMACs)"
echo "  - Loss: S1 Rate-Aware Multi-Point KD (y + 1.0*ctx_t + 0.15*bpp) -> S2 0.75*YUV+0.25*RGB, lambda[40,4200]"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 1: Rate-Aware Multi-Point KD Warmup (6 Epochs, seq_len=3, B=8)
echo "[${VER}] >>> Stage 1: Rate-Aware Multi-Point KD Warmup (6 Ep, seq=3, Vimeo-90K)..."
$PY train_asymmetric.py \
  --stage 1 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --epochs 6 \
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
  --light_updater_blocks 3 \
  --fe_part1_blocks 3 \
  --kd_bpp_weight 0.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 2: Joint End-to-End R-D (15 Epochs, seq_len=7, B=8, 0.75*YUV + 0.25*RGB, lambda[40,4200], tau=1.2)
echo "[${VER}] >>> Stage 2: Joint R-D Fine-Tuning (15 Ep, seq=7, 0.75*YUV+0.25*RGB, lambda[40,4200], tau=1.2)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage1_best.pth" \
  --epochs 15 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 7 \
  --lr 1.5e-4 \
  --cloud_lr 3e-5 \
  --lambda_min 40.0 \
  --lambda_max 4200.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --light_updater_blocks 3 \
  --fe_part1_blocks 3 \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --rgb_loss_weight 0.25 \
  --temporal_tau 1.2 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Archive Stage 1 & Stage 2 training logs into version folder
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
