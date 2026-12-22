#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

# Verify GPU is alive before doing anything
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable - restart container in Portainer!'; print('[GPU OK]', torch.cuda.get_device_name(0))"

# ======================================================================
# PART 1: Complete Post-Training Evaluation & Archiving for v.5.1 (~12 min)
# ======================================================================
VER51="Asymmetric_DCVC-RT_v.5.1"
CKPT51="./checkpoints/${VER51}/${VER51}_stage3_best.pth"
EXP51="./experiments/${VER51}"
BIN51="./out_bin/${VER51}"
mkdir -p "${EXP51}" "${BIN51}" "./exports/${VER51}" "./logs"

echo "======================================================================"
echo "[PART 1] Finishing Evaluation & Cross-Platform Proof for ${VER51}"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"

$PY benchmark_thesis.py \
  --version_name "${VER51}" \
  --student_ckpt "${CKPT51}" \
  --out_bin_dir "${BIN51}" \
  --thesis_dir "${EXP51}"

$PY eval_v3_3_all23.py \
  --version_name "${VER51}" \
  --student_ckpt "${CKPT51}"

$PY eval_crossplatform_v5.py \
  --version_name "${VER51}" \
  --v5_ckpt "${CKPT51}" \
  --out_dir "${EXP51}" \
  --export_dir "./exports/${VER51}"

$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.5.1 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.5.1): archive Asymmetric_DCVC-RT_v.5.1 3-GOP seq=25 + 4-step BPTT + Route 2+3+6 & CIT proof + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.5.1 -m "Asymmetric_DCVC-RT_v.5.1: 3-GOP seq=25 + 4-step BPTT (99.15G / 5.95 TOPS)" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.5.1 --force || true
)

# ======================================================================
# PART 2: Train & Evaluate v.7 (DCVC-UF Single-Step Scale SEM + Route 2+3+6)
# ======================================================================
VER7="Asymmetric_DCVC-RT_v.7"
SAVE7="./checkpoints/${VER7}"
EXP7="./experiments/${VER7}"
BIN7="./out_bin/${VER7}"
mkdir -p "${SAVE7}" "${EXP7}" "${BIN7}" "./exports/${VER7}"

echo "======================================================================"
echo "[PART 2] ${VER7}: DCVC-UF Single-Step Scale SEM + Route 2+3+6 Cross-Platform"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Warm-Start: ${CKPT51}"
echo "  - Edge: 99.15 GMACs (5.95 TOPS << 21 TOPS) + LSQ INT8 QAT"
echo "  - Entropy: Single-Step Scale SEM (--sem_single_scale: 1 consolidated rANS call)"
echo "  - Training: 3 Ep, seq_len=25 (3-GOP), 4-Step BPTT, YUV(4:1:1)+RGB, DMCI+HierQP"
echo "======================================================================"

$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER7}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE7}" \
  --resume "${CKPT51}" \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 25 \
  --bptt_steps 4 \
  --lr 3e-5 \
  --min_lr 1e-6 \
  --cloud_lr 1e-5 \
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
  --sem_single_scale \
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

cp -f "${SAVE7}/${VER7}_train_log_stage3.json" "${EXP7}/${VER7}_train_log_stage3.json"

echo "[${VER7}] >>> 1/4 Kimono 1080p 32f Benchmark..."
$PY benchmark_thesis.py \
  --version_name "${VER7}" \
  --student_ckpt "${SAVE7}/${VER7}_stage3_best.pth" \
  --out_bin_dir "${BIN7}" \
  --thesis_dir "${EXP7}"

echo "[${VER7}] >>> 2/4 All 23-Sequence 96-Frame Generalization Benchmark..."
$PY eval_v3_3_all23.py \
  --version_name "${VER7}" \
  --student_ckpt "${SAVE7}/${VER7}_stage3_best.pth"

echo "[${VER7}] >>> 3/4 Route 2+3+6 Cross-Platform Verification & Dual Artifact Export..."
$PY eval_crossplatform_v5.py \
  --version_name "${VER7}" \
  --v5_ckpt "${SAVE7}/${VER7}_stage3_best.pth" \
  --out_dir "${EXP7}" \
  --export_dir "./exports/${VER7}"

echo "[${VER7}] >>> 4/4 Updating Excel Registry & Pushing to GitHub..."
$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.7 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.7): archive Asymmetric_DCVC-RT_v.7 DCVC-UF Single-Step Scale SEM + Route 2+3+6 + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.7 -m "Asymmetric_DCVC-RT_v.7: DCVC-UF Single-Step Scale SEM (5.95 TOPS) + Route 2+3+6 Cross-Platform" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.7 --force || true
)

echo "======================================================================"
echo "[${VER7}] FULL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
