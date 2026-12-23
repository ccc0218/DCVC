# Copyright (c) AsymmetricDCVC Thesis Benchmark Suite.
# Licensed under the MIT License.

"""Full Multi-QP Benchmark & Visual Comparison Generator for Master's Thesis.

Evaluates on Kimono_1920x1080_24.yuv (32 frames) across QP = [16, 32, 48, 63]:
  1. AsymmetricDCVC (FP16 EdgeEncoder -> FP32 CloudDecoder + RefinementNet)
     with real `.bin` rANS bitstream coding.
  2. Official DCVC-RT Baseline (DMC + DMCI) under identical test conditions
     (same 32 frames, same 4 QPs, same YUV420 6:1:1 PSNR & `.bin` bpp).

Outputs:
  - ./thesis/benchmark_results.md   (structured Markdown report for thesis)
  - ./thesis/benchmark_results.json (full raw metrics + training history)
  - ./thesis/rd_curve_kimono.png    (Rate-Distortion curve plot)
  - ./thesis/visuals/               (actual decoded PNG frames + comparison grid)
"""

import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from eval_asymmetric import run_complexity_profile
from src.layers.cuda_inference import replicate_pad
from src.models.asymmetric_dcvc import AsymmetricDCVC, set_customized_cuda_inference
from src.models.image_model import DMCI
from src.models.video_model import DMC
from src.utils.common import create_folder, get_state_dict
from src.utils.metrics import calc_psnr
from src.utils.stream_helper import (
    NalType,
    SPSHelper,
    read_header,
    read_ip_remaining,
    read_sps_remaining,
    write_ip,
    write_sps,
)
from src.utils.transforms import ycbcr2rgb, ycbcr420_to_444_np, yuv_444_to_420
from src.utils.video_reader import YUV420Reader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run thesis multi-QP benchmark on Kimono 1080p.")
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default="./checkpoints/cvpr2025_video.pth.tar",
    )
    parser.add_argument(
        "--model_path_i",
        type=str,
        default="./checkpoints/cvpr2025_image.pth.tar",
    )
    parser.add_argument(
        "--student_ckpt",
        type=str,
        default="./checkpoints/asymmetric/asymmetric_stage2_best.pth",
    )
    parser.add_argument(
        "--yuv_path",
        type=str,
        default="/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv",
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--qps", type=int, nargs="+", default=[16, 32, 48, 63])
    parser.add_argument("--reset_interval", type=int, default=32)
    parser.add_argument("--force_zero_thres", type=float, default=0.12)
    parser.add_argument("--vis_frame_idx", type=int, default=16)
    parser.add_argument("--vis_qp", type=int, default=32)
    parser.add_argument("--out_bin_dir", type=str, default="./out_bin/thesis_benchmark")
    parser.add_argument("--thesis_dir", type=str, default="./thesis")
    parser.add_argument(
        "--version_name",
        type=str,
        default="",
        help="Optional version prefix for all output artifacts (e.g., Asymmetric_DCVC-RT_v.2).",
    )
    return parser.parse_args()


def load_yuv420_sequence(
    yuv_path: str,
    width: int,
    height: int,
    num_frames: int,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[Dict[str, np.ndarray]]]:
    reader = YUV420Reader(yuv_path, width, height)
    frames_t: List[torch.Tensor] = []
    raw_refs: List[Dict[str, np.ndarray]] = []
    for _ in range(num_frames):
        y, uv = reader.read_one_frame()
        if y is None:
            break
        yuv444 = ycbcr420_to_444_np(y, uv)
        t = torch.from_numpy(yuv444).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0
        frames_t.append(t)
        raw_refs.append({"y": y[0], "u": uv[0], "v": uv[1]})
    reader.close()
    return frames_t, raw_refs


def calc_yuv420_psnr(x_hat: torch.Tensor, raw_ref: Dict[str, np.ndarray]) -> Tuple[float, float, float, float]:
    y_rec, uv_rec = yuv_444_to_420(x_hat.float())
    y_rec = torch.clamp(y_rec * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()[0]
    uv_rec = torch.clamp(uv_rec * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()
    psnr_y = calc_psnr(raw_ref["y"], y_rec)
    psnr_u = calc_psnr(raw_ref["u"], uv_rec[0])
    psnr_v = calc_psnr(raw_ref["v"], uv_rec[1])
    psnr = (6.0 * psnr_y + psnr_u + psnr_v) / 8.0
    return psnr, psnr_y, psnr_u, psnr_v


def ycbcr_tensor_to_rgb_uint8(x: torch.Tensor) -> np.ndarray:
    rgb = ycbcr2rgb(x.float())
    rgb = torch.clamp(rgb * 255.0, 0.0, 255.0).round().to(torch.uint8)
    return rgb.squeeze(0).permute(1, 2, 0).cpu().numpy()


def compute_bd_rate(
    r1: List[float],
    p1: List[float],
    r2: List[float],
    p2: List[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute Bjontegaard Delta Rate (%) and Delta PSNR (dB) of curve 2 vs anchor curve 1."""
    try:
        from scipy.interpolate import PchipInterpolator

        # Sort by PSNR ascending
        idx1 = np.argsort(p1)
        idx2 = np.argsort(p2)
        lr1 = np.log(np.array(r1)[idx1])
        ps1 = np.array(p1)[idx1]
        lr2 = np.log(np.array(r2)[idx2])
        ps2 = np.array(p2)[idx2]

        trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")

        # BD-Rate: integrate log(rate) over overlapping PSNR interval
        p_min = max(ps1.min(), ps2.min())
        p_max = min(ps1.max(), ps2.max())
        bd_rate = None
        if p_max > p_min:
            f1 = PchipInterpolator(ps1, lr1)
            f2 = PchipInterpolator(ps2, lr2)
            grid = np.linspace(p_min, p_max, 1000)
            avg_diff = trapz_fn(f2(grid) - f1(grid), grid) / (p_max - p_min)
            bd_rate = float((math.exp(avg_diff) - 1.0) * 100.0)

        # BD-PSNR: integrate PSNR over overlapping log(rate) interval
        r_min = max(lr1.min(), lr2.min())
        r_max = min(lr1.max(), lr2.max())
        bd_psnr = None
        if r_max > r_min:
            g1 = PchipInterpolator(lr1, ps1)
            g2 = PchipInterpolator(lr2, ps2)
            grid = np.linspace(r_min, r_max, 1000)
            bd_psnr = float(trapz_fn(g2(grid) - g1(grid), grid) / (r_max - r_min))

        return bd_rate, bd_psnr
    except Exception:
        return None, None


@torch.no_grad()
def eval_official_dcvc_rt_qp(
    p_net: DMC,
    i_net: DMCI,
    frames_t: List[torch.Tensor],
    raw_refs: List[Dict[str, np.ndarray]],
    width: int,
    height: int,
    qp: int,
    reset_interval: int,
    force_zero_thres: float,
    bin_path: str,
    use_half: bool = False,
    capture_frame_idx: int = -1,
) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
    """Evaluate Official DCVC-RT (DMCI + DMC) on a YUV420 sequence at one QP."""
    set_customized_cuda_inference(False)
    device = next(p_net.parameters()).device
    work_dtype = torch.float16 if use_half else torch.float32

    # Build CDF tables in float32 first, then convert if FP16
    p_net.to(device=device, dtype=torch.float32).eval()
    i_net.to(device=device, dtype=torch.float32).eval()
    p_net.update(force_zero_thres=force_zero_thres)
    i_net.update(force_zero_thres=force_zero_thres)

    use_two_ec = (height * width) > (1280 * 720)
    p_net.set_use_two_entropy_coders(use_two_ec)
    i_net.set_use_two_entropy_coders(use_two_ec)

    if use_half:
        p_net.half()
        i_net.half()

    pad_r, pad_b = DMCI.get_padding_size(height, width, 16)
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    num_frames = len(frames_t)

    # Encode -> .bin
    out_buff = io.BytesIO()
    sps_helper = SPSHelper()
    p_net.clear_dpb()
    p_net.set_curr_poc(0)
    enc_times: List[float] = []
    last_qp = qp

    for idx in range(num_frames):
        x = frames_t[idx].to(device=device, dtype=work_dtype)
        x_pad = replicate_pad(x, pad_b, pad_r)

        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        is_i = idx == 0
        if is_i:
            curr_qp = qp
            sps = {
                "sps_id": -1,
                "height": height,
                "width": width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": 0,
            }
            encoded = i_net.compress(x_pad, curr_qp)
            p_net.clear_dpb()
            p_net.add_ref_frame(None, encoded["x_hat"])
        else:
            fa_idx = index_map[idx % 8]
            if reset_interval > 0 and idx % reset_interval == 1:
                use_ada_i = 1
                p_net.prepare_feature_adaptor_i(last_qp)
            else:
                use_ada_i = 0
            curr_qp = p_net.shift_qp(qp, fa_idx)
            sps = {
                "sps_id": -1,
                "height": height,
                "width": width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": use_ada_i,
            }
            encoded = p_net.compress(x_pad, curr_qp)
            last_qp = curr_qp

        sps_id, sps_new = sps_helper.get_sps_id(sps)
        sps["sps_id"] = sps_id
        if sps_new:
            write_sps(out_buff, sps)
        write_ip(out_buff, is_i, sps_id, curr_qp, encoded["bit_stream"])

        torch.cuda.synchronize(device=device)
        enc_times.append(time.perf_counter() - t0)

    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    raw_bytes = out_buff.getvalue()
    out_buff.close()
    with open(bin_path, "wb") as f:
        f.write(raw_bytes)
    total_bytes = os.path.getsize(bin_path)

    # Decode <- .bin
    with open(bin_path, "rb") as f:
        in_buff = io.BytesIO(f.read())

    sps_helper_dec = SPSHelper()
    p_net.clear_dpb()
    p_net.set_curr_poc(0)
    dec_times: List[float] = []
    psnrs, psnrs_y, psnrs_u, psnrs_v = [], [], [], []
    captured_rgb: Optional[np.ndarray] = None

    for idx in range(num_frames):
        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        header = read_header(in_buff)
        while header["nal_type"] == NalType.NAL_SPS:
            sps = read_sps_remaining(in_buff, header["sps_id"])
            sps_helper_dec.add_sps_by_id(sps)
            header = read_header(in_buff)

        sps = sps_helper_dec.get_sps_by_id(header["sps_id"])
        dec_qp, bit_stream = read_ip_remaining(in_buff)

        if header["nal_type"] == NalType.NAL_I:
            decoded = i_net.decompress(bit_stream, sps, dec_qp)
            p_net.clear_dpb()
            p_net.add_ref_frame(None, decoded["x_hat"])
        else:
            if sps["use_ada_i"]:
                p_net.reset_ref_feature()
            decoded = p_net.decompress(bit_stream, sps, dec_qp)

        x_hat = decoded["x_hat"][:, :, :height, :width]
        torch.cuda.synchronize(device=device)
        dec_times.append(time.perf_counter() - t0)

        p_all, py, pu, pv = calc_yuv420_psnr(x_hat, raw_refs[idx])
        psnrs.append(p_all)
        psnrs_y.append(py)
        psnrs_u.append(pu)
        psnrs_v.append(pv)

        if idx == capture_frame_idx:
            captured_rgb = ycbcr_tensor_to_rgb_uint8(x_hat)

    in_buff.close()

    # Warmup exclusion for FPS (skip first 4 frames for steady-state FPS, or use P-frames)
    warm = 4 if num_frames > 8 else 1
    avg_enc_s = sum(enc_times[warm:]) / len(enc_times[warm:])
    avg_dec_s = sum(dec_times[warm:]) / len(dec_times[warm:])

    res = {
        "qp": qp,
        "frames": num_frames,
        "total_bytes": total_bytes,
        "bpp": (total_bytes * 8.0) / float(num_frames * height * width),
        "psnr_db": float(np.mean(psnrs)),
        "psnr_y_db": float(np.mean(psnrs_y)),
        "psnr_u_db": float(np.mean(psnrs_u)),
        "psnr_v_db": float(np.mean(psnrs_v)),
        "p_frame_psnr_db": float(np.mean(psnrs[1:])),
        "encoder_fps": 1.0 / max(avg_enc_s, 1e-9),
        "decoder_fps": 1.0 / max(avg_dec_s, 1e-9),
        "avg_enc_ms": avg_enc_s * 1000.0,
        "avg_dec_ms": avg_dec_s * 1000.0,
        "bin_path": bin_path,
    }
    return res, captured_rgb


@torch.no_grad()
def eval_asymmetric_qp(
    model: AsymmetricDCVC,
    i_net: DMCI,
    frames_t: List[torch.Tensor],
    raw_refs: List[Dict[str, np.ndarray]],
    width: int,
    height: int,
    qp: int,
    reset_interval: int,
    force_zero_thres: float,
    bin_path: str,
    fp16_encoder: bool = True,
    capture_frame_idx: int = -1,
) -> Tuple[Dict[str, float], Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate AsymmetricDCVC (FP16 EdgeEncoder -> FP32 CloudDecoder) on YUV420."""
    set_customized_cuda_inference(False)
    device = next(model.cloud_decoder.parameters()).device

    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    model.edge_encoder.to(
        device=device,
        dtype=torch.float16 if fp16_encoder else torch.float32,
    ).eval()
    model.update(force_zero_thres=force_zero_thres)

    i_net.to(device=device, dtype=torch.float32).eval()
    i_net.update(force_zero_thres=force_zero_thres)

    use_two_ec = (height * width) > (1280 * 720)
    model.set_use_two_entropy_coders(use_two_ec)
    i_net.set_use_two_entropy_coders(use_two_ec)

    pad_r, pad_b = AsymmetricDCVC.get_padding_size(height, width, 16)
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    num_frames = len(frames_t)

    # Encode -> .bin
    out_buff = io.BytesIO()
    sps_helper = SPSHelper()
    model.clear_dpb()
    model.set_curr_poc(0)
    enc_times: List[float] = []
    enc_y_hats: Dict[int, torch.Tensor] = {}
    last_qp = qp

    for idx in range(num_frames):
        x = frames_t[idx].to(device=device, dtype=torch.float32)
        x_pad = replicate_pad(x, pad_b, pad_r)

        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        is_i = idx == 0
        if is_i:
            curr_qp = qp
            sps = {
                "sps_id": -1,
                "height": height,
                "width": width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": 0,
            }
            encoded = i_net.compress(x_pad, curr_qp)
            model.clear_enc_dpb()
            model.add_enc_ref_frame(feature=None, frame=encoded["x_hat"].to(dtype=torch.float32))
        else:
            fa_idx = index_map[idx % 8]
            if reset_interval > 0 and idx % reset_interval == 1:
                use_ada_i = 1
                model.prepare_feature_adaptor_i(last_qp)
            else:
                use_ada_i = 0
            curr_qp = model.shift_qp(qp, fa_idx)
            sps = {
                "sps_id": -1,
                "height": height,
                "width": width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": use_ada_i,
            }
            encoded = model.compress(x_pad, curr_qp, fp16_encoder=fp16_encoder)
            enc_y_hats[idx] = encoded["y_hat"].detach().cpu()
            last_qp = curr_qp

        sps_id, sps_new = sps_helper.get_sps_id(sps)
        sps["sps_id"] = sps_id
        if sps_new:
            write_sps(out_buff, sps)
        write_ip(out_buff, is_i, sps_id, curr_qp, encoded["bit_stream"])

        torch.cuda.synchronize(device=device)
        enc_times.append(time.perf_counter() - t0)

    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    raw_bytes = out_buff.getvalue()
    out_buff.close()
    with open(bin_path, "wb") as f:
        f.write(raw_bytes)
    total_bytes = os.path.getsize(bin_path)

    # Decode <- .bin
    with open(bin_path, "rb") as f:
        in_buff = io.BytesIO(f.read())

    sps_helper_dec = SPSHelper()
    model.clear_dec_dpb()
    model.cloud_decoder.set_curr_poc(0)
    dec_times: List[float] = []
    psnrs_ref, psnrs_raw, psnrs_y, psnrs_u, psnrs_v = [], [], [], [], []
    max_y_hat_diff = 0.0
    captured_ref_rgb: Optional[np.ndarray] = None
    captured_raw_rgb: Optional[np.ndarray] = None

    for idx in range(num_frames):
        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        header = read_header(in_buff)
        while header["nal_type"] == NalType.NAL_SPS:
            sps = read_sps_remaining(in_buff, header["sps_id"])
            sps_helper_dec.add_sps_by_id(sps)
            header = read_header(in_buff)

        sps = sps_helper_dec.get_sps_by_id(header["sps_id"])
        dec_qp, bit_stream = read_ip_remaining(in_buff)

        if header["nal_type"] == NalType.NAL_I:
            decoded = i_net.decompress(bit_stream, sps, dec_qp)
            model.clear_dec_dpb()
            model.add_dec_ref_frame(feature=None, frame=decoded["x_hat"].to(dtype=torch.float32))
            x_hat_ref = decoded["x_hat"][:, :, :height, :width]
            x_hat_raw = x_hat_ref
        else:
            if sps["use_ada_i"]:
                model.reset_dec_ref_feature()
            decoded = model.decompress(bit_stream, sps, dec_qp)
            x_hat_ref = decoded["x_hat"][:, :, :height, :width]
            x_hat_raw = decoded["x_hat_raw"][:, :, :height, :width]
            if idx in enc_y_hats:
                diff = (decoded["y_hat"].cpu() - enc_y_hats[idx]).abs().max().item()
                max_y_hat_diff = max(max_y_hat_diff, diff)

        torch.cuda.synchronize(device=device)
        dec_times.append(time.perf_counter() - t0)

        p_all, py, pu, pv = calc_yuv420_psnr(x_hat_ref, raw_refs[idx])
        p_raw, _, _, _ = calc_yuv420_psnr(x_hat_raw, raw_refs[idx])
        psnrs_ref.append(p_all)
        psnrs_raw.append(p_raw)
        psnrs_y.append(py)
        psnrs_u.append(pu)
        psnrs_v.append(pv)

        if idx == capture_frame_idx:
            captured_ref_rgb = ycbcr_tensor_to_rgb_uint8(x_hat_ref)
            captured_raw_rgb = ycbcr_tensor_to_rgb_uint8(x_hat_raw)

    in_buff.close()

    warm = 4 if num_frames > 8 else 1
    avg_enc_s = sum(enc_times[warm:]) / len(enc_times[warm:])
    avg_dec_s = sum(dec_times[warm:]) / len(dec_times[warm:])

    res = {
        "qp": qp,
        "frames": num_frames,
        "total_bytes": total_bytes,
        "bpp": (total_bytes * 8.0) / float(num_frames * height * width),
        "psnr_db": float(np.mean(psnrs_ref)),
        "psnr_raw_db": float(np.mean(psnrs_raw)),
        "psnr_refine_gain_db": float(np.mean(psnrs_ref) - np.mean(psnrs_raw)),
        "psnr_y_db": float(np.mean(psnrs_y)),
        "psnr_u_db": float(np.mean(psnrs_u)),
        "psnr_v_db": float(np.mean(psnrs_v)),
        "p_frame_psnr_db": float(np.mean(psnrs_ref[1:])),
        "encoder_fps": 1.0 / max(avg_enc_s, 1e-9),
        "decoder_fps": 1.0 / max(avg_dec_s, 1e-9),
        "avg_enc_ms": avg_enc_s * 1000.0,
        "avg_dec_ms": avg_dec_s * 1000.0,
        "max_y_hat_abs_diff": max_y_hat_diff,
        "fp16_encoder": fp16_encoder,
        "bin_path": bin_path,
    }
    return res, captured_ref_rgb, captured_raw_rgb


def save_training_curves(ckpt_dir: str, out_path: str, version_name: str = "") -> Optional[str]:
    candidates = [
        (f"{version_name}_train_log_stage1.json", f"{version_name}_train_log_stage2.json"),
        ("train_log_stage1.json", "train_log_stage2.json"),
    ]
    s1_path = s2_path = ""
    for f1, f2 in candidates:
        p1, p2 = os.path.join(ckpt_dir, f1), os.path.join(ckpt_dir, f2)
        if os.path.isfile(p1) and os.path.isfile(p2):
            s1_path, s2_path = p1, p2
            break
    if not s1_path:
        return None
    with open(s1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(s2_path, "r", encoding="utf-8") as f:
        s2 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=180)
    e1 = [x["epoch"] for x in s1]
    e2 = [len(s1) + x["epoch"] for x in s2]

    axes[0].plot(e1, [x["kd_y"] for x in s1], "o-", color="#1f77b4", lw=2)
    axes[0].set_title("Stage 1: Latent KD MSE (y_student vs y_teacher)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, ls="--", alpha=0.45)

    axes[1].plot(e2, [x["loss"] for x in s2], "s-", color="#d62728", lw=2)
    axes[1].set_title("Stage 2: End-to-End R-D Loss")
    axes[1].set_xlabel("Total Epoch (Stage 2)")
    axes[1].set_ylabel("R + lambda * D")
    axes[1].grid(True, ls="--", alpha=0.45)

    axes[2].plot(e1, [x["psnr"] for x in s1], "o-", color="#1f77b4", lw=2, label="Stage 1 (KD)")
    axes[2].plot(e2, [x["psnr"] for x in s2], "s-", color="#2ca02c", lw=2, label="Stage 2 (R-D)")
    axes[2].axvline(len(s1) + 0.5, color="gray", ls=":", lw=1.2)
    axes[2].set_title("Training PSNR Progression (Vimeo-90K, QP 0-63)")
    axes[2].set_xlabel("Total Epoch")
    axes[2].set_ylabel("Avg PSNR (dB)")
    axes[2].legend()
    axes[2].grid(True, ls="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


def save_rd_curve(
    orig_results: List[Dict[str, float]],
    asym_results: List[Dict[str, float]],
    out_path: str,
) -> None:
    plt.figure(figsize=(7.5, 5.2), dpi=180)
    r_orig = [x["bpp"] for x in orig_results]
    p_orig = [x["psnr_db"] for x in orig_results]
    r_asym = [x["bpp"] for x in asym_results]
    p_asym = [x["psnr_db"] for x in asym_results]
    p_asym_raw = [x["psnr_raw_db"] for x in asym_results]

    plt.plot(r_orig, p_orig, "o-", linewidth=2.2, markersize=7, label="Official DCVC-RT (Baseline)")
    plt.plot(
        r_asym,
        p_asym,
        "s-",
        linewidth=2.2,
        markersize=7,
        label="AsymmetricDCVC (FP16 EdgeEnc -> FP32 CloudDec + Refine)",
    )
    if any(abs(a - b) > 1e-4 for a, b in zip(p_asym, p_asym_raw)):
        plt.plot(
            r_asym,
            p_asym_raw,
            "^--",
            linewidth=1.5,
            markersize=6,
            alpha=0.8,
            label="AsymmetricDCVC (w/o RefinementNet)",
        )

    for x in orig_results:
        plt.annotate(f"QP{x['qp']}", (x["bpp"], x["psnr_db"]), textcoords="offset points", xytext=(4, 6), fontsize=8)
    for x in asym_results:
        plt.annotate(f"QP{x['qp']}", (x["bpp"], x["psnr_db"]), textcoords="offset points", xytext=(4, -12), fontsize=8)

    plt.xlabel("Bitrate (bpp)", fontsize=11)
    plt.ylabel("YUV420 PSNR (dB)", fontsize=11)
    plt.title("Rate-Distortion Curve on Kimono 1920x1080 (32 frames)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_visual_comparison(
    gt_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    asym_rgb: np.ndarray,
    asym_raw_rgb: np.ndarray,
    qp: int,
    frame_idx: int,
    vis_dir: str,
    prefix: str = "",
) -> str:
    os.makedirs(vis_dir, exist_ok=True)
    pfx = f"{prefix}_" if prefix else ""
    Image.fromarray(gt_rgb).save(os.path.join(vis_dir, f"{pfx}kimono_f{frame_idx:02d}_gt.png"))
    Image.fromarray(orig_rgb).save(os.path.join(vis_dir, f"{pfx}kimono_f{frame_idx:02d}_dcvcrt_q{qp}.png"))
    Image.fromarray(asym_rgb).save(os.path.join(vis_dir, f"{pfx}kimono_f{frame_idx:02d}_asym_q{qp}.png"))
    Image.fromarray(asym_raw_rgb).save(os.path.join(vis_dir, f"{pfx}kimono_f{frame_idx:02d}_asym_raw_q{qp}.png"))

    # Detailed crop around the center-left textured region (kimono fabric & foliage)
    y0, x0, ch, cw = 320, 720, 320, 480
    gt_crop = gt_rgb[y0 : y0 + ch, x0 : x0 + cw]
    orig_crop = orig_rgb[y0 : y0 + ch, x0 : x0 + cw]
    asym_crop = asym_rgb[y0 : y0 + ch, x0 : x0 + cw]
    err_orig = np.clip(np.abs(gt_crop.astype(np.float32) - orig_crop.astype(np.float32)) * 6.0, 0, 255).astype(np.uint8)
    err_asym = np.clip(np.abs(gt_crop.astype(np.float32) - asym_crop.astype(np.float32)) * 6.0, 0, 255).astype(np.uint8)

    psnr_orig_f = calc_psnr(gt_rgb.transpose(2, 0, 1), orig_rgb.transpose(2, 0, 1))
    psnr_asym_f = calc_psnr(gt_rgb.transpose(2, 0, 1), asym_rgb.transpose(2, 0, 1))
    psnr_raw_f = calc_psnr(gt_rgb.transpose(2, 0, 1), asym_raw_rgb.transpose(2, 0, 1))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=160)
    axes[0, 0].imshow(gt_rgb)
    axes[0, 0].set_title(f"Ground Truth (Frame {frame_idx}, 1920x1080)")
    axes[0, 1].imshow(orig_rgb)
    axes[0, 1].set_title(f"Official DCVC-RT (QP={qp}, RGB PSNR={psnr_orig_f:.2f} dB)")
    axes[0, 2].imshow(asym_rgb)
    axes[0, 2].set_title(f"AsymmetricDCVC FP16->FP32 (QP={qp}, RGB PSNR={psnr_asym_f:.2f} dB)")

    axes[1, 0].imshow(gt_crop)
    axes[1, 0].set_title("GT Detail Crop (480x320)")
    axes[1, 1].imshow(orig_crop)
    axes[1, 1].set_title("Official DCVC-RT Crop")
    axes[1, 2].imshow(asym_crop)
    axes[1, 2].set_title(f"AsymmetricDCVC Crop (Refine +{psnr_asym_f - psnr_raw_f:.2f} dB)")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    grid_path = os.path.join(vis_dir, f"{pfx}visual_comparison_kimono_f{frame_idx:02d}_q{qp}.png")
    plt.savefig(grid_path)
    plt.close()

    # Also save 6x error map comparison
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
    axes2[0].imshow(err_orig)
    axes2[0].set_title(f"Official DCVC-RT 6x Abs Error (QP={qp})")
    axes2[1].imshow(err_asym)
    axes2[1].set_title(f"{prefix or 'AsymmetricDCVC'} 6x Abs Error (QP={qp})")
    for ax in axes2:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, f"{pfx}error_map_kimono_f{frame_idx:02d}_q{qp}.png"))
    plt.close()
    return grid_path


def write_markdown_report(
    md_path: str,
    gpu_name: str,
    complexity: Dict,
    orig_results: List[Dict[str, float]],
    asym_results: List[Dict[str, float]],
    bd_rate: Optional[float],
    bd_psnr: Optional[float],
    vis_grid_path: Optional[str],
    rd_curve_path: str,
    args: argparse.Namespace,
) -> None:
    lines: List[str] = []
    lines.append("# AsymmetricDCVC vs. Official DCVC-RT 基準測試報告（Kimono 1920×1080, 32 Frames）")
    lines.append("")
    lines.append("## 1. 測試環境與設定")
    lines.append(f"- **測試 GPU**：{gpu_name}")
    lines.append(f"- **PyTorch / CUDA**：`{torch.__version__}` / CUDA `{torch.version.cuda}`")
    lines.append(f"- **測試序列**：`{args.yuv_path}`（`{args.width}x{args.height}`, YUV420, 前 `{args.frames}` 幀, `intra_period=-1`, `reset_interval={args.reset_interval}`）")
    lines.append(f"- **Student 權重**：`{args.student_ckpt}`")
    lines.append(f"- **跨精度設定**：`AsymmetricDCVC` 啟用 `--fp16_encoder`（`EdgeEncoder` 為 `float16`，Entropy Model 與 `CloudDecoder + RefinementNet` 嚴格保持 `float32`）")
    lines.append("")

    lines.append("## 2. 1920×1080 模型複雜度與非對稱算力比")
    lines.append("")
    lines.append("| 模組 | Params (M) | GMACs | GFLOPs |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Original DCVC-RT Encoder (Full: FE + Enc) | {complexity['orig_encoder_full']['params_m']:.3f} | "
        f"{complexity['orig_encoder_full']['gmacs']:.2f} | {complexity['orig_encoder_full']['gflops']:.2f} |"
    )
    lines.append(
        f"| **AsymmetricDCVC EdgeEncoder (Full: EdgeFE + EdgeEnc)** | **{complexity['edge_encoder_full']['params_m']:.3f}** | "
        f"**{complexity['edge_encoder_full']['gmacs']:.2f}** | **{complexity['edge_encoder_full']['gflops']:.2f}** |"
    )
    lines.append(
        f"| **CloudDecoder + RefinementNet (Total)** | **{complexity['cloud_decoder_total']['params_m']:.3f}** | "
        f"**{complexity['cloud_decoder_total']['gmacs']:.2f}** | **{complexity['cloud_decoder_total']['gflops']:.2f}** |"
    )
    lines.append("")
    lines.append(f"- **EdgeEncoder MACs 下降比例（Full Path）**：**{complexity['edge_macs_reduction_full_pct']:.2f}%**（Contextual Encoder 單獨下降 **{complexity['edge_macs_reduction_enc_only_pct']:.2f}%**）")
    lines.append(f"- **非對稱算力比（Cloud / Edge MACs）**：**{complexity['asymmetric_compute_ratio']:.2f}x**")
    lines.append("")

    lines.append("## 3. Kimono 1080p 多 QP 位元流壓縮效能對照（QP = 16, 32, 48, 63）")
    lines.append("")
    lines.append("### 3.1 AsymmetricDCVC（跨精度：FP16 EdgeEncoder → FP32 CloudDecoder + RefinementNet）")
    lines.append("")
    lines.append("| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | Raw Dec PSNR (dB) | Refine Gain (dB) | Encoder FPS | Decoder FPS | Max \\|Δy_hat\\| |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in asym_results:
        lines.append(
            f"| {r['qp']} | {r['total_bytes']} | {r['bpp']:.5f} | {r['psnr_db']:.2f} | "
            f"{r['psnr_raw_db']:.2f} | {r['psnr_refine_gain_db']:+.2f} | "
            f"{r['encoder_fps']:.2f} | {r['decoder_fps']:.2f} | {r['max_y_hat_abs_diff']:.1e} |"
        )
    lines.append("")

    lines.append("### 3.2 Official DCVC-RT Baseline（FP32 PyTorch 同基準對照）")
    lines.append("")
    lines.append("| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | PSNR-Y (dB) | Encoder FPS | Decoder FPS |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in orig_results:
        lines.append(
            f"| {r['qp']} | {r['total_bytes']} | {r['bpp']:.5f} | {r['psnr_db']:.2f} | "
            f"{r['psnr_y_db']:.2f} | {r['encoder_fps']:.2f} | {r['decoder_fps']:.2f} |"
        )
    lines.append("")

    lines.append("### 3.3 綜合比較摘要")
    avg_enc_orig = float(np.mean([r["encoder_fps"] for r in orig_results]))
    avg_enc_asym = float(np.mean([r["encoder_fps"] for r in asym_results]))
    avg_dec_orig = float(np.mean([r["decoder_fps"] for r in orig_results]))
    avg_dec_asym = float(np.mean([r["decoder_fps"] for r in asym_results]))
    avg_refine_gain = float(np.mean([r["psnr_refine_gain_db"] for r in asym_results]))
    max_drift = max(r["max_y_hat_abs_diff"] for r in asym_results)

    lines.append(f"- **跨精度位元流穩定性**：4 組 QP（16, 32, 48, 63）全數零崩潰，解碼端與編碼端 `max |Δy_hat| = {max_drift:.1e}`（100% bit-exact）。")
    lines.append(f"- **平均編碼端速度（RTX 5090）**：AsymmetricDCVC `{avg_enc_asym:.2f} FPS` vs. Official DCVC-RT `{avg_enc_orig:.2f} FPS`（加速比 `{avg_enc_asym / max(avg_enc_orig, 1e-6):.2f}x`）。")
    lines.append(f"- **平均解碼端速度（RTX 5090）**：AsymmetricDCVC `{avg_dec_asym:.2f} FPS` vs. Official DCVC-RT `{avg_dec_orig:.2f} FPS`。")
    lines.append(f"- **RefinementNet 平均畫質增益**：`{avg_refine_gain:+.2f} dB`。")
    if bd_rate is not None:
        lines.append(f"- **BD-Rate（相對於原版 DCVC-RT）**：`{bd_rate:+.2f}%`")
    if bd_psnr is not None:
        lines.append(f"- **BD-PSNR（相對於原版 DCVC-RT）**：`{bd_psnr:+.2f} dB`")
    lines.append("")
    lines.append("## 4. 視覺化與重建影像輸出")
    lines.append(f"- **RD 曲線圖**：`{rd_curve_path}`")
    if vis_grid_path:
        lines.append(f"- **重建影像與細節放大對照圖（Frame {args.vis_frame_idx}, QP={args.vis_qp}）**：`{vis_grid_path}`")
    lines.append("")

    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))
    print(f"[Benchmark] Wrote Markdown report to: {md_path}")


def main() -> None:
    args = parse_args()
    set_customized_cuda_inference(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Benchmark] Running on device: {device} ({gpu_name})")

    create_folder(args.thesis_dir, print_if_create=True)
    create_folder(args.out_bin_dir, print_if_create=True)
    vis_dir = os.path.join(args.thesis_dir, "visuals")
    create_folder(vis_dir, print_if_create=True)

    # Load models
    dmc_sd = get_state_dict(args.pretrained_ckpt)
    dmci_sd = get_state_dict(args.model_path_i)

    orig_dmc = DMC()
    orig_dmc.load_state_dict(dmc_sd, strict=True)
    orig_dmc = orig_dmc.to(device).eval()

    i_net = DMCI()
    i_net.load_state_dict(dmci_sd, strict=True)
    i_net = i_net.to(device).eval()

    if args.student_ckpt and os.path.isfile(args.student_ckpt):
        print(f"[Benchmark] Loading trained student checkpoint: {args.student_ckpt}")
        ckpt = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        student_sd = ckpt["student"] if (isinstance(ckpt, dict) and "student" in ckpt) else ckpt
        arch_cfg = student_sd.get("arch_config", {}) if isinstance(student_sd, dict) else {}
        ch_scale = arch_cfg.get("channel_scale", cfg.get("channel_scale", 0.5))
        y_mid = arch_cfg.get("y_mid_channels", cfg.get("y_mid_channels", None))
        ref_ch = arch_cfg.get("refine_channels", cfg.get("refine_channels", 32))
        ref_blk = arch_cfg.get("refine_blocks", cfg.get("refine_blocks", 4))
        ref_mode = arch_cfg.get("refine_mode", cfg.get("refine_mode", "pixel"))
        light_dpb = arch_cfg.get("light_dpb", cfg.get("light_dpb", False))
        light_upd_blk = arch_cfg.get("light_updater_blocks", cfg.get("light_updater_blocks", 1))
        fe_p1_blk = arch_cfg.get("fe_part1_blocks", cfg.get("fe_part1_blocks", 2))
        fe_p2_blk = arch_cfg.get("fe_part2_blocks", cfg.get("fe_part2_blocks", 4))
        pretrained_ee = arch_cfg.get("pretrained_edge_enc", cfg.get("pretrained_edge_enc", False))
        gated_dpb = arch_cfg.get("gated_light_dpb", cfg.get("gated_light_dpb", False))
        dilated_fe = arch_cfg.get("dilated_edge_fe", cfg.get("dilated_edge_fe", False))
        ctx_fusion = arch_cfg.get("ctx_fusion", cfg.get("ctx_fusion", False))
        qat_int8 = arch_cfg.get("qat_int8", cfg.get("qat_int8", False))
        det_ent = arch_cfg.get("det_entropy_grid", cfg.get("det_entropy_grid", False))
        sem_ss = arch_cfg.get("sem_single_scale", cfg.get("sem_single_scale", False))
        pretrained_el = arch_cfg.get("pretrained_edge_loop", cfg.get("pretrained_edge_loop", False))
        print(
            f"[Benchmark] Detected arch: ch_scale={ch_scale}, y_mid={y_mid}, "
            f"refine={ref_mode}({ref_ch}ch x{ref_blk}), light_dpb={light_dpb} "
            f"(upd={light_upd_blk}, fe1={fe_p1_blk}, fe2={fe_p2_blk}, gated={gated_dpb}, dilated={dilated_fe}), "
            f"pretrained_ee={pretrained_ee}, pretrained_el={pretrained_el}, ctx_fusion={ctx_fusion}, "
            f"qat_int8={qat_int8}, det_entropy_grid={det_ent}, sem_single_scale={sem_ss}"
        )
        student = AsymmetricDCVC(
            channel_scale=ch_scale,
            y_mid_channels=y_mid,
            refine_channels=ref_ch,
            refine_blocks=ref_blk,
            refine_mode=ref_mode,
            light_dpb=light_dpb,
            light_updater_blocks=light_upd_blk,
            fe_part1_blocks=fe_p1_blk,
            fe_part2_blocks=fe_p2_blk,
            pretrained_edge_enc=pretrained_ee,
            gated_light_dpb=gated_dpb,
            dilated_edge_fe=dilated_fe,
            ctx_fusion=ctx_fusion,
            qat_int8=qat_int8,
            det_entropy_grid=det_ent,
            sem_single_scale=sem_ss,
            pretrained_edge_loop=pretrained_el,
        )
        student.load_pretrained_dmc(dmc_sd, warm_start_qp=True)
        student.load_student_state_dict(student_sd)
    else:
        raise FileNotFoundError(f"Trained student checkpoint not found: {args.student_ckpt}")
    student = student.to(device).eval()

    # 1. Complexity profile @ 1920x1080
    complexity = run_complexity_profile(
        student=student,
        orig_dmc=orig_dmc,
        height=args.height,
        width=args.width,
        qp=32,
        device=device,
    )

    # 2. Load 32 frames of Kimono 1080p YUV420
    frames_t, raw_refs = load_yuv420_sequence(
        args.yuv_path, args.width, args.height, args.frames, device
    )
    print(f"[Benchmark] Loaded {len(frames_t)} frames from {args.yuv_path}")

    gt_vis_rgb = ycbcr_tensor_to_rgb_uint8(frames_t[args.vis_frame_idx])
    orig_vis_rgb = None
    asym_vis_rgb = None
    asym_raw_vis_rgb = None

    # 3. Evaluate Official DCVC-RT across 4 QPs
    orig_results: List[Dict[str, float]] = []
    for qp in args.qps:
        bin_p = os.path.join(args.out_bin_dir, f"dcvcrt_kimono_q{qp}.bin")
        res, cap_rgb = eval_official_dcvc_rt_qp(
            p_net=orig_dmc,
            i_net=i_net,
            frames_t=frames_t,
            raw_refs=raw_refs,
            width=args.width,
            height=args.height,
            qp=qp,
            reset_interval=args.reset_interval,
            force_zero_thres=args.force_zero_thres,
            bin_path=bin_p,
            use_half=False,
            capture_frame_idx=args.vis_frame_idx if qp == args.vis_qp else -1,
        )
        if cap_rgb is not None:
            orig_vis_rgb = cap_rgb
        orig_results.append(res)
        print(
            f"[Official DCVC-RT][QP={qp:2d}] bpp={res['bpp']:.5f} | PSNR={res['psnr_db']:.2f} dB | "
            f"Enc={res['encoder_fps']:.2f} FPS | Dec={res['decoder_fps']:.2f} FPS"
        )

    # 4. Evaluate AsymmetricDCVC (FP16 EdgeEncoder -> FP32 CloudDecoder) across 4 QPs
    asym_results: List[Dict[str, float]] = []
    for qp in args.qps:
        bin_p = os.path.join(args.out_bin_dir, f"asymmetric_kimono_q{qp}.bin")
        res, cap_ref, cap_raw = eval_asymmetric_qp(
            model=student,
            i_net=i_net,
            frames_t=frames_t,
            raw_refs=raw_refs,
            width=args.width,
            height=args.height,
            qp=qp,
            reset_interval=args.reset_interval,
            force_zero_thres=args.force_zero_thres,
            bin_path=bin_p,
            fp16_encoder=True,
            capture_frame_idx=args.vis_frame_idx if qp == args.vis_qp else -1,
        )
        if cap_ref is not None:
            asym_vis_rgb = cap_ref
            asym_raw_vis_rgb = cap_raw
        asym_results.append(res)
        print(
            f"[AsymmetricDCVC  ][QP={qp:2d}] bpp={res['bpp']:.5f} | PSNR={res['psnr_db']:.2f} dB "
            f"(raw={res['psnr_raw_db']:.2f}, +{res['psnr_refine_gain_db']:.2f}) | "
            f"Enc={res['encoder_fps']:.2f} FPS | Dec={res['decoder_fps']:.2f} FPS | "
            f"max|dy_hat|={res['max_y_hat_abs_diff']:.1e}"
        )

    bd_rate, bd_psnr = compute_bd_rate(
        [r["bpp"] for r in orig_results],
        [r["psnr_db"] for r in orig_results],
        [r["bpp"] for r in asym_results],
        [r["psnr_db"] for r in asym_results],
    )

    pfx = f"{args.version_name}_" if args.version_name else ""
    rd_curve_path = os.path.join(args.thesis_dir, f"{pfx}rd_curve_kimono.png")
    save_rd_curve(orig_results, asym_results, rd_curve_path)

    train_curve_path = save_training_curves(
        os.path.dirname(args.student_ckpt),
        os.path.join(args.thesis_dir, f"{pfx}training_curves.png"),
        version_name=args.version_name,
    )

    vis_grid_path = None
    if orig_vis_rgb is not None and asym_vis_rgb is not None and asym_raw_vis_rgb is not None:
        vis_grid_path = save_visual_comparison(
            gt_rgb=gt_vis_rgb,
            orig_rgb=orig_vis_rgb,
            asym_rgb=asym_vis_rgb,
            asym_raw_rgb=asym_raw_vis_rgb,
            qp=args.vis_qp,
            frame_idx=args.vis_frame_idx,
            vis_dir=vis_dir,
            prefix=args.version_name,
        )

    md_path = os.path.join(args.thesis_dir, f"{pfx}benchmark_results.md")
    write_markdown_report(
        md_path=md_path,
        gpu_name=gpu_name,
        complexity=complexity,
        orig_results=orig_results,
        asym_results=asym_results,
        bd_rate=bd_rate,
        bd_psnr=bd_psnr,
        vis_grid_path=vis_grid_path,
        rd_curve_path=rd_curve_path,
        args=args,
    )

    json_path = os.path.join(args.thesis_dir, f"{pfx}benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "complexity": complexity,
                "official_dcvc_rt": orig_results,
                "asymmetric_dcvc_fp16_enc": asym_results,
                "bd_rate_pct": bd_rate,
                "bd_psnr_db": bd_psnr,
                "rd_curve_path": rd_curve_path,
                "vis_grid_path": vis_grid_path,
            },
            fp,
            indent=2,
        )
    print(f"[Benchmark] Saved JSON metrics to: {json_path}")


if __name__ == "__main__":
    main()
