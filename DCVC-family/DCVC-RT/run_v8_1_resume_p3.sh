#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.8.1"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}" "./logs"

# Verify GPU is alive
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('[GPU OK]', torch.cuda.get_device_name(0))"

echo "======================================================================"
echo "[${VER}] Resuming Phase 3 (Stage 3b: seq=25, BPTT-4, 3 Ep, bs=1 grad_accum=8 OOM-safe) + Phase 4 Full Eval"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Resume from: ${SAVE_DIR}/${VER}_p3a_stage3_best.pth"
echo "  Pure-INT16 scale fix: --k_w 1024 --k_a 128 (4x activation headroom -> lossless 0/31)"
echo "======================================================================"

# Phase 3: Stage 3b 3-GOP Ultra-Long Polish (25f, BPTT-4, LSQ INT8 QAT, 3 Ep, bs=2 grad_accum=4 -> 18,464 steps/ep)
echo "[${VER}] >>> Phase 3/4: Stage 3b 3-GOP Ultra-Long Polish (3 Ep, seq=25, BPTT-4, bs=2) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_p3a_stage3_best.pth" \
  --epochs 3 \
  --batch_size 1 \
  --grad_accum 8 \
  --crop_size 256 \
  --seq_len 25 \
  --bptt_steps 4 \
  --lr 1.2e-5 \
  --cloud_lr 5e-6 \
  --min_lr 1e-6 \
  --lambda_min 15.0 \
  --lambda_max 3600.0 \
  --pretrained_edge_loop \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --light_updater_blocks 2 \
  --gated_light_dpb \
  --refine_mode super_ltr \
  --refine_channels 256 \
  --refine_blocks 8 \
  --ctx_fusion \
  --qat_int8 \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --yuv_weights 2 1 1 \
  --rgb_loss_weight 0.45 \
  --ctx_align_weight 0.2 \
  --int16_range_reg 5e-4 \
  --temporal_tau 1.06 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.5 \
  --static_prob 0.28 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_p3a_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3a.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# Phase 4: Full Automated Evaluation, Fixed Pure-INT16 Proof, Export & GitHub Sync
echo "[${VER}] >>> Phase 4/4: Full Evaluation, Cross-Platform Proof (k_w=1024, k_a=128) & Archiving at $(date '+%Y-%m-%d %H:%M:%S')..."

echo "[${VER}] >>> 1/4 Kimono 1080p 32f Benchmark..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

echo "[${VER}] >>> 2/4 All 23-Sequence 96-Frame Generalization Benchmark..."
$PY eval_v3_3_all23.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth"

echo "[${VER}] >>> 3/4 Route 2+3+6 Pure-INT16 Cross-Platform Proof (k_w=1024, k_a=128) & Dual Export..."
$PY eval_crossplatform_v5.py \
  --version_name "${VER}" \
  --v5_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_dir "${EXP_DIR}" \
  --export_dir "./exports/${VER}" \
  --k_w 1024 \
  --k_a 128

echo "[${VER}] >>> 4/4 Updating Excel Registry & Pushing to GitHub..."
$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.8.1 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.8.1): complete Phase 3 (seq=25 BPTT-4) + lossless Pure-INT16 (k_w=1024, k_a=128) + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.8.1 -m "Asymmetric_DCVC-RT_v.8.1: Complete Phase 3 (seq=25 BPTT-4) + Lossless Pure-INT16 (0/31)" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.8.1 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL RESUME PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
