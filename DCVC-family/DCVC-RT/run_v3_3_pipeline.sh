#!/usr/bin/env bash
set -euo pipefail

cd /root/DCVC/DCVC-family/DCVC-RT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

PY=/opt/miniconda3/envs/py312/bin/python
VER="Asymmetric_DCVC-RT_v.3.3"
PREV_CKPT="./checkpoints/Asymmetric_DCVC-RT_v.3.2/Asymmetric_DCVC-RT_v.3.2_stage3_best.pth"
SAVE_DIR="./checkpoints/${VER}"
EXP_DIR="./experiments/${VER}"
BIN_DIR="./out_bin/${VER}"
DATA_MIX="/workspace/G/BVI-DVC/OK:4,/workspace/G/BVI-AOM/OK:4,/workspace/G/vimeo_32/data/vimeo-32:1"

mkdir -p "${SAVE_DIR}" "${EXP_DIR}" "${BIN_DIR}" "./logs"

echo "======================================================================"
echo "[${VER}] 96-Frame Anti-Drift & Multi-Dataset Generalization Pipeline started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  - Warm-start from: ${PREV_CKPT} (33 Ep converged)"
echo "  - Edge FULL Closed-Loop: 75.11 GMACs (-70.23%, <21 TOPS Xavier NX, 0 extra Edge MACs)"
echo "  - 4 Root-Cause Fixes:"
echo "    1. Real frozen DMCI I-frame compression during training (--use_dmci_iframe)"
echo "    2. Official hierarchical index_map + lambda(curr_qp) (--hierarchical_qp)"
echo "    3. Mid-clip Cloud use_ada_i refresh training (--train_refresh_prob 0.5 at t=9)"
echo "    4. Sharp BVI-DVC(x4) + BVI-AOM(x4) + Vimeo-32(x1) + 15% static/slow-motion aug"
echo "  - Schedule: Stage 2 (6 Ep, seq=9, B=6) -> Stage 3 (3 Ep, seq=17, B=2x4=8)"
echo "GPU: CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "======================================================================"

# Stage 2: 1-GOP Hierarchical DMCI + BVI/Vimeo-32 Joint R-D (6 Epochs, seq=9, B=6)
echo "[${VER}] >>> Stage 2: Hierarchical DMCI + BVI-DVC/AOM + Vimeo-32 (6 Ep, seq=9, B=6)..."
$PY train_asymmetric.py \
  --stage 2 \
  --version_name "${VER}" \
  --dataset_dir "${DATA_MIX}" \
  --save_dir "${SAVE_DIR}" \
  --resume "${PREV_CKPT}" \
  --epochs 6 \
  --batch_size 6 \
  --crop_size 256 \
  --seq_len 9 \
  --lr 8e-5 \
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
  --temporal_tau 1.15 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --static_prob 0.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200

# Stage 3: 2-GOP Long-Sequence + Mid-Clip Refresh Training (3 Epochs, seq=17, eff B=8)
echo "[${VER}] >>> Stage 3: 2-GOP Long-Seq + Mid-Clip Refresh (3 Ep, seq=17, B=2x4=8)..."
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
  --temporal_tau 1.1 \
  --use_dmci_iframe \
  --hierarchical_qp \
  --train_refresh_prob 0.5 \
  --static_prob 0.15 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 400

# Archive training logs
cp -f "${SAVE_DIR}/${VER}_train_log_stage2.json" "${EXP_DIR}/${VER}_train_log_stage2.json"
cp -f "${SAVE_DIR}/${VER}_train_log_stage3.json" "${EXP_DIR}/${VER}_train_log_stage3.json"

# 1. Standard 4-QP Kimono 1080p 32f Benchmark & Visual Export
echo "[${VER}] >>> Running 4-QP Kimono 1080p 32f Benchmark & Visual Export..."
$PY benchmark_thesis.py \
  --version_name "${VER}" \
  --student_ckpt "${SAVE_DIR}/${VER}_stage3_best.pth" \
  --out_bin_dir "${BIN_DIR}" \
  --thesis_dir "${EXP_DIR}"

# 2. 96-Frame Key-Sequence Verification (FourPeople, HoneyBee, BQTerrace, Kimono)
echo "[${VER}] >>> Running 96-Frame Anti-Drift Verification (FourPeople, HoneyBee, BQTerrace, Kimono)..."
$PY - << 'PYEOF' | tee "${EXP_DIR}/${VER}_96f_drift_check.txt"
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path("src/cpp").resolve()))
from benchmark_thesis import eval_asymmetric_qp, load_yuv420_sequence
from benchmark_multi_dataset import load_asymmetric_model
from benchmark_traditional_codecs import compute_bd_rate
from src.models.asymmetric_dcvc import set_customized_cuda_inference
from src.models.image_model import DMCI
from src.utils.common import get_state_dict

device = torch.device("cuda:0")
set_customized_cuda_inference(False)
dmc_sd = get_state_dict("./checkpoints/cvpr2025_video.pth.tar")
dmci_sd = get_state_dict("./checkpoints/cvpr2025_image.pth.tar")
i_net = DMCI().to(device).eval(); i_net.load_state_dict(dmci_sd, strict=True)
model = load_asymmetric_model("./checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth", dmc_sd, device)

with open("experiments/multi_dataset_eval/multi_dataset_benchmark_results.json") as f:
    ref = json.load(f)["raw_results"]

seqs = [
    ("HEVC_ClassE", "FourPeople", "/workspace/G/Jem_Test_Sequence/ClassE/FourPeople_1280x720_60.yuv", 1280, 720),
    ("UVG", "HoneyBee", "/workspace/G/Test_Sequence_UVG_YUV/UVG_HoneyBee_1920x1080_120fps_420_8bit.yuv", 1920, 1080),
    ("HEVC_ClassB", "BQTerrace", "/workspace/G/Jem_Test_Sequence/ClassB/BQTerrace_1920x1080_60.yuv", 1920, 1080),
    ("HEVC_ClassB", "Kimono", "/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv", 1920, 1080),
]

out_json = {}
print("=== v.3.3 96-Frame Key-Sequence Verification (vs x264 med, x265 med, Official DCVC-RT) ===")
for ds, name, path, W, H in seqs:
    frames_t, raw_refs = load_yuv420_sequence(path, W, H, 96, device)
    rows = []
    for qp in [16, 32, 48, 63]:
        r, _, _ = eval_asymmetric_qp(
            model=model, i_net=i_net, frames_t=frames_t, raw_refs=raw_refs,
            width=W, height=H, qp=qp, reset_interval=32, force_zero_thres=0.12,
            bin_path=f"./out_bin/Asymmetric_DCVC-RT_v.3.3/{name}_96f_q{qp}.bin",
            fp16_encoder=True, capture_frame_idx=-1,
        )
        rows.append(r)
    out_json[name] = rows
    rm, pm = [x["bpp"] for x in rows], [x["psnr_db"] for x in rows]
    r264, p264 = [x["bpp"] for x in ref[ds][name]["H.264_x264_medium"]], [x["psnr_db"] for x in ref[ds][name]["H.264_x264_medium"]]
    r265, p265 = [x["bpp"] for x in ref[ds][name]["H.265_x265_medium"]], [x["psnr_db"] for x in ref[ds][name]["H.265_x265_medium"]]
    roff, poff = [x["bpp"] for x in ref[ds][name]["Official_DCVC-RT"]], [x["psnr_db"] for x in ref[ds][name]["Official_DCVC-RT"]]
    b264, _ = compute_bd_rate(r264, p264, rm, pm)
    b265, _ = compute_bd_rate(r265, p265, rm, pm)
    boff, _ = compute_bd_rate(roff, poff, rm, pm)
    maxd = max(x["max_y_hat_abs_diff"] for x in rows)
    efps = sum(x["encoder_fps"] for x in rows) / 4.0
    print(f"  [{name:10s} 96f] vs x264: {b264 if b264 is not None else 0:+6.2f}% | vs x265: {b265 if b265 is not None else 0:+6.2f}% | vs DCVC-RT: {boff if boff is not None else 0:+6.2f}% | Enc={efps:.1f} FPS | max|dy|={maxd:.1e}")
    del frames_t, raw_refs
    torch.cuda.empty_cache()

with open("./experiments/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_96f_spotcheck.json", "w") as f:
    json.dump(out_json, f, indent=2)
PYEOF

# Auto-refresh Master Excel Registry
echo "[${VER}] >>> Updating Master Excel Registry..."
$PY experiments/update_registry.py

echo "======================================================================"
echo "[${VER}] Pipeline COMPLETED at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"
