#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
WAIT_PID="${1:-43101}"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

echo "======================================================================"
echo "[Auto-Queue] Waiting for v.3.3 (PID ${WAIT_PID}) to complete: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
if kill -0 "${WAIT_PID}" 2>/dev/null; then
  tail --pid="${WAIT_PID}" -f /dev/null
fi
echo "[Auto-Queue] v.3.3 finished at: $(date '+%Y-%m-%d %H:%M:%S')"

# ======================================================================
# STEP A: Full 23-Sequence 96-Frame Eval & GitHub Archive for v.3.3
# ======================================================================
if [ -f "./checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth" ]; then
  echo "[Auto-Queue] >>> Evaluating Asymmetric_DCVC-RT_v.3.3 on all 23 sequences (96f)..."
  $PY eval_v3_3_all23.py \
    --version_name "Asymmetric_DCVC-RT_v.3.3" \
    --student_ckpt "./checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth"

  $PY experiments/update_registry.py

  (
    cd /root/DCVC
    git add \
      DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.3.3 \
      DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
      DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
    git commit -m "results(v.3.3): archive Asymmetric_DCVC-RT_v.3.3 Kimono 32f + 23-seq 96f generalization results" || true
    git tag -fa Asymmetric_DCVC-RT_v.3.3 -m "Asymmetric_DCVC-RT_v.3.3: DMCI I-frame + hierarchical lambda + BVI-DVC/AOM 96f anti-drift" || true
    git push origin asymmetric-dcvc || true
    git push origin Asymmetric_DCVC-RT_v.3.3 --force || true
  )
fi

# ======================================================================
# STEP B: Asymmetric_DCVC-RT_v.4 (LSQ W8A8 INT8 QAT + Deterministic Cross-Platform Boundary)
# ======================================================================
VER="Asymmetric_DCVC-RT_v.4"
PREV_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./exports/${VER}"

echo "======================================================================"
echo "[${VER}] Cross-Platform Deterministic Boundary + LSQ INT8 QAT started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Warm-start from: ${PREV_CKPT}"
echo "  - Edge: LSQ W8A8 INT8 QAT on EdgeContextualEncoder (Xavier NX 21 TOPS INT8!)"
echo "  - Cross-Platform Boundary: Deterministic INT16 K=512 + Explicit 64-Level Log-Scale Table"
echo "  - Schedule: Stage 2 (4 Ep, seq=9, B=6) -> Stage 3 (2 Ep, seq=17, eff B=8)"
echo "======================================================================"

$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${PREV_CKPT}" \
  --epochs 4 \
  --batch_size 6 \
  --crop_size 256 \
  --seq_len 9 \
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
  --qat_int8 \
  --det_entropy_grid \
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

$PY train_asymmetric.py \
  --stage 3 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${SAVE_DIR}/${VER}_stage2_best.pth" \
  --epochs 2 \
  --batch_size 2 \
  --grad_accum 4 \
  --crop_size 256 \
  --seq_len 17 \
  --lr 2.5e-5 \
  --cloud_lr 8e-6 \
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
  --qat_int8 \
  --det_entropy_grid \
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

cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# ======================================================================
# STEP C: Full Evaluation Suite (Kimono 32f + 23-Seq 96f + Cross-Platform Ablation + ONNX)
# ======================================================================
echo "[${VER}] >>> 1/3 Kimono 1080p 32f Benchmark..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

echo "[${VER}] >>> 2/3 All 23-Sequence 96-Frame Generalization Benchmark..."
$PY eval_v3_3_all23.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth"

echo "[${VER}] >>> 3/3 Cross-Platform Drift Ablation & Jetson Xavier NX ONNX Export..."
$PY eval_crossplatform_v4.py \
  --v33_ckpt "${PREV_CKPT}" \
  --v4_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_dir "${EXP_DIR}" \
  --export_dir "./exports/${VER}"

$PY experiments/update_registry.py

(
  cd /root/DCVC
  git add \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_v.4 \
    DCVC-family/DCVC-RT/experiments/multi_dataset_eval \
    DCVC-family/DCVC-RT/experiments/Asymmetric_DCVC-RT_Registry.xlsx
  git commit -m "results(v.4): archive Asymmetric_DCVC-RT_v.4 INT8 LSQ QAT + Cross-Platform Deterministic Boundary + 23-seq 96f" || true
  git tag -fa Asymmetric_DCVC-RT_v.4 -m "Asymmetric_DCVC-RT_v.4: LSQ W8A8 INT8 QAT Edge + Deterministic INT16/64-Scale Cross-Platform Boundary + Jetson ONNX" || true
  git push origin asymmetric-dcvc || true
  git push origin Asymmetric_DCVC-RT_v.4 --force || true
)

echo "======================================================================"
echo "[${VER}] FULL PIPELINE COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
