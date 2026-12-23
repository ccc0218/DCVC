#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.8"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_VIMEO90K="/workspace/G/vimeo_90k/vimeo_septuplet"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}" "./logs"

# Verify GPU is alive before launching multi-day run
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable - restart container in Portainer!'; print('[GPU OK]', torch.cuda.get_device_name(0))"

echo "======================================================================"
echo "[${VER}] Journal-Grade Pretrained-Subspace 256ch Edge + DualRef-LTR Multi-Scale Cloud Super-Decoder"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Edge Architecture (< 21 TOPS Xavier NX INT8):"
echo "    * Full 256ch Pretrained-Subspace Edge Loop: adapt_p(2.1G) + FE(2+2, 68.8G) + Enc(59.9G, LSQ INT8) + StateDec(1-blk, 33.2G)"
echo "    * Edge Closed-Loop = 164.0 GMACs (9.84 TOPS) | Including ALL 62.5G Entropy = 226.5 GMACs (13.59 TOPS INT8 << 21 TOPS)"
echo "  - Cloud Super-Decoder (0 Edge MACs):"
echo "    * Dual-Reference Window Cross-Attention (Short-Term t-1 + Long-Term I-frame LTR) + 8x 256ch NAFBlocks + 1/4 Spatial Detail Head"
echo "  - Cross-Platform Guarantee (Route 2+3+6 + Range-Bounded Pure-INT16):"
echo "    * Private Enc LSQ INT8 QAT + 85-Conv Shared Loop Pure-INT16 + Activation Range Reg [-48, 48]"
echo "  - 4-Phase Multi-Day Schedule (~54h total, < 72h budget):"
echo "    * Phase 1 (Stage 1, 8 Ep, seq=5): 5-Point Subspace KD (y + ctx_t + ctx + state + 0.15*bpp)"
echo "    * Phase 2 (Stage 2, 12 Ep, seq=9): Joint R-D + Cloud Super-Decoder + DMCI + HierQP + BVI/Vimeo32"
echo "    * Phase 3 (Stage 3a, 4 Ep, seq=17, BPTT-3): 2-GOP Long-Seq + LSQ W8A8 INT8 QAT"
echo "    * Phase 4 (Stage 3b, 3 Ep, seq=25, BPTT-4): 3-GOP Ultra-Long Polish"
echo "    * Phase 5: Auto Eval (Kimono + 23-seq 96f + Pure-INT16 Proof + ONNX/INT16 Export + Registry + GitHub)"
echo "======================================================================"

# Phase 1: 5-Point Pretrained-Subspace Distillation (8 Ep, Vimeo-90K seq=5, B=8, ~3.2 hr)
echo "[${VER}] >>> Phase 1/5: Stage 1 5-Point Subspace KD (8 Ep, seq=5) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 1 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_VIMEO90K}" \
  --save_dir "${SAVE_DIR}" \
  --epochs 8 \
  --batch_size 8 \
  --crop_size 256 \
  --seq_len 5 \
  --lr 1.5e-4 \
  --min_lr 5e-6 \
  --pretrained_edge_loop \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --light_updater_blocks 1 \
  --refine_mode super_ltr \
  --refine_channels 256 \
  --refine_blocks 8 \
  --ctx_fusion \
  --kd_bpp_weight 0.15 \
  --kd_state_weight 1.0 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Phase 2: Asymmetric Joint R-D + Cloud Super-Decoder Co-Training (12 Ep, seq=9, eff B=8, ~15 hr)
echo "[${VER}] >>> Phase 2/5: Stage 2 Joint R-D + Cloud Super-Decoder (12 Ep, seq=9) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage1_best.pth" \
  --epochs 12 \
  --batch_size 4 \
  --grad_accum 2 \
  --crop_size 256 \
  --seq_len 9 \
  --bptt_steps 2 \
  --lr 8e-5 \
  --cloud_lr 2.5e-5 \
  --min_lr 2e-6 \
  --lambda_min 30.0 \
  --lambda_max 3600.0 \
  --pretrained_edge_loop \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --light_updater_blocks 1 \
  --refine_mode super_ltr \
  --refine_channels 256 \
  --refine_blocks 8 \
  --ctx_fusion \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --yuv_weights 4 1 1 \
  --rgb_loss_weight 0.35 \
  --ctx_align_weight 0.2 \
  --int16_range_reg 1e-4 \
  --temporal_tau 1.12 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --static_prob 0.18 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 250

# Phase 3: 2-GOP Long-Seq (17f, BPTT-3) + LSQ W8A8 INT8 QAT (4 Ep, eff B=8, ~16 hr)
echo "[${VER}] >>> Phase 3/5: Stage 3a 2-GOP Long-Seq + LSQ INT8 QAT (4 Ep, seq=17, BPTT-3) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}_p3a" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 4 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 17 \
  --bptt_steps 3 \
  --lr 3.5e-5 \
  --cloud_lr 1.2e-5 \
  --min_lr 2e-6 \
  --lambda_min 30.0 \
  --lambda_max 3600.0 \
  --pretrained_edge_loop \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --light_updater_blocks 1 \
  --refine_mode super_ltr \
  --refine_channels 256 \
  --refine_blocks 8 \
  --ctx_fusion \
  --qat_int8 \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --yuv_weights 4 1 1 \
  --rgb_loss_weight 0.35 \
  --ctx_align_weight 0.2 \
  --int16_range_reg 1e-4 \
  --temporal_tau 1.08 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.4 \
  --static_prob 0.18 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

# Phase 4: 3-GOP Ultra-Long Polish (25f, BPTT-4, LSQ INT8 QAT, 3 Ep, eff B=8, ~19 hr)
echo "[${VER}] >>> Phase 4/5: Stage 3b 3-GOP Ultra-Long Polish (3 Ep, seq=25, BPTT-4) at $(date '+%Y-%m-%d %H:%M:%S')..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_p3a_stage3_best.pth" \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 25 \
  --bptt_steps 4 \
  --lr 1.5e-5 \
  --cloud_lr 6e-6 \
  --min_lr 1e-6 \
  --lambda_min 30.0 \
  --lambda_max 3600.0 \
  --pretrained_edge_loop \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --light_updater_blocks 1 \
  --refine_mode super_ltr \
  --refine_channels 256 \
  --refine_blocks 8 \
  --ctx_fusion \
  --qat_int8 \
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --yuv_weights 4 1 1 \
  --rgb_loss_weight 0.35 \
  --ctx_align_weight 0.2 \
  --int16_range_reg 1e-4 \
  --temporal_tau 1.06 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.5 \
  --static_prob 0.20 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

cp -f "${SAVE_DIR}/${VER}_train_log_stage1.json" "${EXP_DIR}/${VER}_train_log_stage1.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_p3a_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3a.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# Phase 5: Full Automated Benchmark, Cross-Platform Verification, Export & GitHub Sync
echo "[${VER}] >>> Phase 5/5: Full Evaluation, Cross-Platform Proof & Archiving at $(date '+%Y-%m-%d %H:%M:%S')..."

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
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.8 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.8): archive Asymmetric_DCVC-RT_v.8 Pretrained-Subspace 256ch Edge + DualRef-LTR Super-Decoder + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.8 -m "Asymmetric_DCVC-RT_v.8: Journal-Grade 256ch Pretrained-Subspace Edge (<21 TOPS) + DualRef-LTR Cloud Super-Decoder" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.8 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL 4-PHASE JOURNAL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
