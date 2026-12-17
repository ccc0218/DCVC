#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.5.1"
V5_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.5/Asymmetric_DCVC-RT_v.5_stage3_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}" "./logs"

echo "======================================================================"
echo "[${VER}] Zero-Bloat Flagship Refinement: 3-GOP seq=25 + 4-Step BPTT + YUV(4:1:1)+RGB"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Base Checkpoint: ${V5_CKPT} (99.15 GMACs / 5.95 TOPS << 21 TOPS, Lossless Pure-INT16)"
echo "  - Upgrades (ZERO extra Edge MACs):"
echo "    * 3-GOP Ultra-Long Sequence (seq_len=25, I + 24 P-frames) + random t=9/17 refresh"
echo "    * 4-Step Unrolled BPTT (--bptt_steps 4) propagating gradients across 4 frames (Edge+Cloud)"
echo "    * Evaluation-Aligned Dual Loss: 0.65 * YUV(4:1:1) + 0.35 * RGB (no chroma starvation)"
echo "    * Balanced static_prob=0.18 + Low Cosine LR (2.5e-5 -> 1e-6, cloud_lr=6e-6) + LSQ INT8 QAT"
echo "  - Post-Eval: Kimono 32f + ALL 23-Seq 96f + Pure-INT16 Cross-Platform Proof + ONNX"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

echo "[${VER}] >>> Stage 3-Refine: 3-GOP seq=25 + 4-Step BPTT + LSQ INT8 QAT (3 Ep)..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${V5_CKPT}" \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 25 \
  --bptt_steps 4 \
  --lr 2.5e-5 \
  --min_lr 1e-6 \
  --cloud_lr 6e-6 \
  --lambda_min 35.0 \
  --lambda_max 3800.0 \
  --channel_scale 0.5 \
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --light_updater_blocks 2 \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --pretrained_edge_enc \
  --ctx_fusion \
  --qat_int8 \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --yuv_weights 4 1 1 \
  --rgb_loss_weight 0.35 \
  --ctx_align_weight 0.2 \
  --temporal_tau 1.06 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.5 \
  --static_prob 0.18 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# 1. Kimono 1080p 32f Benchmark
echo "[${VER}] >>> 1/4 Kimono 1080p 32f Benchmark..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

# 2. Full 23-Sequence 96-Frame Generalization Eval (UVG + HEVC Class B/C/D/E)
echo "[${VER}] >>> 2/4 All 23-Sequence 96-Frame Generalization Benchmark..."
$PY eval_v3_3_all23.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth"

# 3. True Pure-Integer INT16 Cross-Platform Proof + Jetson Xavier NX ONNX Export
echo "[${VER}] >>> 3/4 Pure-Integer INT16 Cross-Platform Verification & ONNX Export..."
$PY eval_crossplatform_v5.py \
  --version_name "${VER}" \
  --v5_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_dir "${EXP_DIR}" \
  --export_dir "./exports/${VER}"

# 4. Refresh Excel & Sync GitHub
echo "[${VER}] >>> 4/4 Updating Excel Registry & Pushing to GitHub..."
$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.5.1 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.5.1): archive Asymmetric_DCVC-RT_v.5.1 3-GOP seq=25 + 4-Step BPTT + Lossless Pure-INT16 + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.5.1 -m "Asymmetric_DCVC-RT_v.5.1: 3-GOP seq=25 + 4-Step BPTT (99.15G / 5.95 TOPS) + Pure-INT16 Cross-Platform" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.5.1 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
