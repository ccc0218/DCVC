#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.5"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_VIMEO90K="/workspace/G/vimeo_90k/vimeo_septuplet"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}" "./logs"

echo "======================================================================"
echo "[${VER}] DCVC-RT-Grade Pretrained 256ch EdgeEncoder + Pure-INT16 Cross-Platform Pipeline"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Edge Architecture (< 21 TOPS Xavier NX INT8):"
echo "    * FULL Pretrained DCVC-RT 256ch Encoder (59.85 GMACs, WSiLUChunkAdd)"
echo "    * Compact 128ch EdgeFE (part1=2, part2=2) + 2-blk QP LightStateUpdater + 1x1 ctx_up"
echo "    * Full Closed-Loop Edge ~95-99 GMACs (-61% vs DCVC-RT 252.3G, <6 TOPS INT8@30fps)"
echo "  - Stage 1 (5 Ep, seq=3): Multi-Point Context KD (y + ctx_t + ctx_edge_up + 0.1*bpp)"
echo "  - Stage 2 (6 Ep, seq=9): DMCI I-frame + Hierarchical lambda(curr_qp) + BVI-DVC/AOM+Vimeo32"
echo "  - Stage 3 (3 Ep, seq=17): 2-GOP Long-Seq + Refresh + LSQ W8A8 INT8 QAT"
echo "  - Post-Eval: Kimono 32f + ALL 23-Seq 96f + Pure-INT16 Cross-Platform Proof + ONNX"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 1: Multi-Point Context & Latent Alignment KD (5 Ep, Vimeo-90K seq=3, B=8, ~1.2 hr)
echo "[${VER}] >>> Stage 1: Multi-Point Context KD (y + ctx_t + ctx_edge_up + 0.1*bpp, 5 Ep)..."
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
  --refine_mode wca_large \
  --refine_channels 192 \
  --refine_blocks 6 \
  --light_dpb \
  --light_updater_blocks 2 \
  --fe_part1_blocks 2 \
  --fe_part2_blocks 2 \
  --pretrained_edge_enc \
  --ctx_fusion \
  --kd_bpp_weight 0.1 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 2: Hierarchical DMCI + BVI-DVC/AOM + Vimeo-32 Joint R-D (6 Ep, seq=9, B=6, ~4.0 hr)
echo "[${VER}] >>> Stage 2: Hierarchical DMCI + BVI-DVC/AOM + Vimeo-32 Joint R-D (6 Ep, seq=9)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage1_best.pth" \
  --epochs 6 \
  --batch_size 6 \
  --crop_size 256 \
  --seq_len 9 \
  --lr 1e-4 \
  --cloud_lr 1.5e-5 \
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
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --rgb_loss_weight 0.5 \
  --ctx_align_weight 0.2 \
  --temporal_tau 1.15 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --static_prob 0.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 3: 2-GOP Long-Seq + Mid-Clip Refresh + LSQ W8A8 INT8 QAT (3 Ep, seq=17, eff B=8, ~9.0 hr)
echo "[${VER}] >>> Stage 3: 2-GOP Long-Seq + Refresh + LSQ W8A8 INT8 QAT (3 Ep, seq=17)..."
$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 17 \
  --lr 4e-5 \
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
  --unfreeze_cloud \
  --dual_colorspace_loss \
  --rgb_loss_weight 0.5 \
  --ctx_align_weight 0.2 \
  --temporal_tau 1.1 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.5 \
  --static_prob 0.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

cp -f "${SAVE_DIR}/${VER}_train_log_stage1.json" "${EXP_DIR}/${VER}_train_log_stage1.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# 1. Kimono 1080p 32f Benchmark (both FP16 Stage 2 & INT8 QAT Stage 3)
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
  --v5_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_dir "${EXP_DIR}" \
  --export_dir "./exports/${VER}"

# 4. Refresh Excel & Sync GitHub
echo "[${VER}] >>> 4/4 Updating Excel Registry & Pushing to GitHub..."
$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.5 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.5): archive Asymmetric_DCVC-RT_v.5 Pretrained 256ch Edge + INT8 QAT + Pure-INT16 Cross-Platform + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.5 -m "Asymmetric_DCVC-RT_v.5: Pretrained 256ch Edge (<21 TOPS) + LSQ INT8 QAT + Pure-INT16 Cross-Platform Zero-Error" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.5 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
