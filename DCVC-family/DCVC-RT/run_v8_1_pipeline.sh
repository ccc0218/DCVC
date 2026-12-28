#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.8.1"
PREV_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.8/Asymmetric_DCVC-RT_v.8_stage3_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}" "./logs"

# Verify GPU is alive
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable - restart container in Portainer!'; print('[GPU OK]', torch.cuda.get_device_name(0))"

echo "======================================================================"
echo "[${VER}] Static-Zero-Drift + Chroma-Balanced + Bounded Convex Memory Gate (Warm-Started from v.8)"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Edge Architecture (< 21 TOPS Xavier NX INT8):"
echo "    * 256ch Pretrained-Subspace Edge Loop: adapt_p(2.1G) + FE(2+2, 68.8G) + Enc(59.9G, LSQ INT8)"
echo "      + 2-Block Pretrained StateDecoder(50.4G) + Bounded Convex Memory Gate(4.3G)"
echo "    * Edge Closed-Loop = 185.5 GMACs (11.13 TOPS) | Including ALL 62.5G Entropy = 248.0 GMACs (14.88 TOPS INT8 << 21 TOPS)"
echo "  - Targeted Fixes from v.8 Frame-by-Frame Diagnosis:"
echo "    * Fix 1 (Chroma -6.6~-9.0 dB Collapse): yuv_weights=(2,1,1) + rgb_loss_weight=0.45 (2x stronger U/V)"
echo "    * Fix 2 (Static Drift on Class E / HoneyBee): 2-blk StateDec + Bounded Convex Gate + Semi-Static Surveillance Aug (0.28)"
echo "    * Fix 3 (Low-QP Bitrate Floor): lambda_min=15.0 (down from 30.0) to match Official DCVC-RT low-bpp range"
echo "    * Fix 4 (Zero INT16 Overflow): Strict convex gate + int16_range_reg=5e-4"
echo "  - 3-Phase Warm-Start Schedule (~37h total, < 72h budget):"
echo "    * Phase 1 (Stage 2, 6 Ep, seq=9): Warm-start from v.8 + adapt 2nd StateDec blk & Convex Gate"
echo "    * Phase 2 (Stage 3a, 3 Ep, seq=17, BPTT-3): 2-GOP Long-Seq + LSQ W8A8 INT8 QAT"
echo "    * Phase 3 (Stage 3b, 3 Ep, seq=25, BPTT-4): 3-GOP Ultra-Long Polish"
echo "    * Phase 4: Full Auto Eval (Kimono + 23-seq 96f + Pure-INT16 Proof + ONNX/INT16 Export + Registry + GitHub)"
echo "======================================================================"

# Phase 1: Stage 2 Warm-Start Adaptation (6 Ep, seq=9, eff B=8, ~7.5 hr)
echo "[${VER}] >>> Phase 1/4: Stage 2 Warm-Start Adaptation (6 Ep, seq=9) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${PREV_CKPT}" \
  --warm_start_partial \
  --epochs 6 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 9 \
  --bptt_steps 2 \
  --lr 6e-5 \
  --cloud_lr 2e-5 \
  --min_lr 2e-6 \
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
  --temporal_tau 1.12 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --static_prob 0.28 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 250

# Phase 2: Stage 3a 2-GOP Long-Seq (17f, BPTT-3) + LSQ W8A8 INT8 QAT (3 Ep, eff B=8, ~12 hr)
echo "[${VER}] >>> Phase 2/4: Stage 3a 2-GOP Long-Seq + LSQ INT8 QAT (3 Ep, seq=17, BPTT-3) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}_p3a" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 3 \
  --batch_size 1 \
  --grad_accum 8 \
  --crop_size 256 \
  --seq_len 17 \
  --bptt_steps 3 \
  --lr 3e-5 \
  --cloud_lr 1e-5 \
  --min_lr 2e-6 \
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
  --temporal_tau 1.08 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.4 \
  --static_prob 0.28 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

# Phase 3: Stage 3b 3-GOP Ultra-Long Polish (25f, BPTT-4, LSQ INT8 QAT, 3 Ep, eff B=8, ~18 hr)
echo "[${VER}] >>> Phase 3/4: Stage 3b 3-GOP Ultra-Long Polish (3 Ep, seq=25, BPTT-4) at $(date '+%Y-%m-%d %H:%M:%S')..."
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

# Phase 4: Full Automated Evaluation, Cross-Platform Proof, Export & GitHub Sync
echo "[${VER}] >>> Phase 4/4: Full Evaluation, Cross-Platform Proof & Archiving at $(date '+%Y-%m-%d %H:%M:%S')..."

echo "[${VER}] >>> 1/4 Kimono 1080p 32f Benchmark..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

echo "[${VER}] >>> 2/4 All 23-Sequence 96-Frame Generalization Benchmark (UVG + HEVC B/C/D/E)..."
$PY eval_v3_3_all23.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth"

echo "[${VER}] >>> 3/4 Route 2+3+6 Pure-INT16 Cross-Platform Proof & Dual Deployment Export..."
$PY eval_crossplatform_v5.py \
  --version_name "${VER}" \
  --v5_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_dir "${EXP_DIR}" \
  --export_dir "./exports/${VER}"

echo "[${VER}] >>> 4/4 Updating Excel Registry & Pushing to GitHub..."
$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.8.1 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.8.1): archive Asymmetric_DCVC-RT_v.8.1 Bounded Convex Gate + Chroma-Balanced + Semi-Static Aug + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.8.1 -m "Asymmetric_DCVC-RT_v.8.1: 2-blk Bounded Convex Gate + Chroma-Balanced + Semi-Static Surveillance Aug (<21 TOPS)" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.8.1 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
