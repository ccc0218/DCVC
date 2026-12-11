#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.3.2"
PREV_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.3.1/Asymmetric_DCVC-RT_v.3.1_stage2_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_VIMEO90K="/workspace/G/vimeo_90k/vimeo_septuplet"
DATA_VIMEO32="/workspace/G/vimeo_32/data/vimeo-32"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] Context-Aligned Light-DPB + Long-Seq Anti-Drift Pipeline started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Warm-start from: ${PREV_CKPT} (already 21 Ep converged on Edge + Light-DPB)"
echo "  - Edge FULL Closed-Loop: 75.11 GMACs (-70.23%, 4.51 TFLOPS@30fps, <21 TOPS Xavier NX, 0 extra Edge MACs)"
echo "  - Cloud Upgrades: CloudContextFusion (fuses Edge ctx_edge into Cloud ctx) + Unfrozen Cloud FE"
echo "  - Anti-Chroma-Drift: 0.5*YUV + 0.5*RGB, lambda[35,3800], ctx_align_weight=0.20"
echo "  - Schedule: Stage 2 (8 Ep, Vimeo-90K seq=7) -> Stage 3 (4 Ep, vimeo_32 seq=16, eff B=8)"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 2: Dual-DPB Context Alignment + Balanced Dual-Colorspace R-D (8 Epochs, seq=7, B=8, ~5-6 hr)
echo "[${VER}] >>> Stage 2: Context-Fusion & Balanced Dual-Colorspace R-D (8 Ep, seq=7, Vimeo-90K)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${PREV_CKPT}" \
  --epochs 8 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 7 \
  --lr 1e-4 \
  --cloud_lr 1.5e-5 \
  --lambda_min 35.0 \
  --lambda_max 3800.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --light_updater_blocks 3 \
  --fe_part1_blocks 3 \
  --ctx_fusion \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --rgb_loss_weight 0.5 \
  --ctx_align_weight 0.2 \
  --temporal_tau 1.2 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 3: Long-Sequence Anti-Chroma-Drift Training (4 Epochs, seq=16, vimeo_32, B=2 x accum=4 = eff B=8, ~8.5 hr)
echo "[${VER}] >>> Stage 3: Long-Sequence Anti-Drift Training (4 Ep, seq=16, vimeo_32, eff B=8)..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO32}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 4 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 16 \
  --lr 5e-5 \
  --cloud_lr 1e-5 \
  --lambda_min 35.0 \
  --lambda_max 3800.0 \
  --channel_scale 0.5 \
  --y_mid_channels 96 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --light_updater_blocks 3 \
  --fe_part1_blocks 3 \
  --ctx_fusion \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --rgb_loss_weight 0.5 \
  --ctx_align_weight 0.2 \
  --temporal_tau 1.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Archive Stage 2 & Stage 3 training logs into version folder
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# Automatic Multi-QP Kimono 1080p Benchmark & Visual Export (evaluate Stage 3 best)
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
