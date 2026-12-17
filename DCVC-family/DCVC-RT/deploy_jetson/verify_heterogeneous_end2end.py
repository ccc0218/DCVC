#!/usr/bin/env python3
"""Physical Heterogeneous Edge (Jetson Xavier NX ARM) -> Cloud (RTX 5090 x86) Verifier.

Implements the final thesis Cross-Platform Strategy (Route 2 + Route 3 + Route 6):
  - Private Edge Backbone (`EdgeContextualEncoder`, 59.85G): TensorRT INT8 / FP16 on Xavier NX
  - Localized Shared Path (`EdgeFE + LightUpdater + Shared Entropy`, 96 Conv): PureInt16Conv2d (INT16->INT32)
  - Private Cloud Backbone (`CloudDecoder + WCA-Large`, 418.78G): FP32 on RTX 5090

Usage:
  [DEV端/bash - Xavier NX] Encode real .bin bitstream + save y_hat SHA256 digest:
    python deploy_jetson/verify_heterogeneous_end2end.py --mode edge_encode \
      --ckpt Asymmetric_DCVC-RT_v.5.1_stage3_best.pth --yuv Kimono_1920x1080_24.yuv \
      --width 1920 --height 1080 --frames 32 --qp 32 --out_dir ./xavier_out

  [Server端/container - RTX 5090] Decode .bin + verify exact bit-level match (max|dy_hat| == 0.0):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /opt/miniconda3/envs/py312/bin/python \
      deploy_jetson/verify_heterogeneous_end2end.py --mode cloud_decode \
      --ckpt checkpoints/Asymmetric_DCVC-RT_v.5.1/Asymmetric_DCVC-RT_v.5.1_stage3_best.pth \
      --yuv /workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv \
      --width 1920 --height 1080 --frames 32 --qp 32 --in_dir ./xavier_out
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from benchmark_multi_dataset import load_asymmetric_model
from benchmark_thesis import calc_yuv420_psnr, load_yuv420_sequence
from eval_crossplatform_v5 import _enable_pure_int16_entropy
from src.layers.cuda_inference import replicate_pad
from src.models.asymmetric_dcvc import AsymmetricDCVC, set_customized_cuda_inference
from src.models.image_model import DMCI
from src.models.quant_crossplatform import DeterministicBoundaryQuantizer
from src.utils.common import get_state_dict


def _build_pure_int16_model(ckpt_path: str, dmc_path: str, device: torch.device, use_log_lut: bool) -> AsymmetricDCVC:
    dmc_sd = get_state_dict(dmc_path)
    model = load_asymmetric_model(ckpt_path, dmc_sd, device)
    n_conv = _enable_pure_int16_entropy(model, k_w=512, k_a=512)
    if use_log_lut:
        model.cloud_decoder.det_boundary = DeterministicBoundaryQuantizer(
            k_ctx=512.0, k_mean=512.0, scale_min=0.05, scale_max=64.0, scale_levels=64
        ).to(device)
    print(f"[CrossPlatform] Enabled Localized Shared-Path Pure-INT16 ({n_conv} Conv, log_lut={use_log_lut})")
    return model


@torch.no_grad()
def run_edge_encode(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_customized_cuda_inference(False)
    i_net = DMCI().to(device).eval()
    i_net.load_state_dict(get_state_dict(args.i_ckpt), strict=True)
    i_net.update(force_zero_thres=0.12)

    model = _build_pure_int16_model(args.ckpt, args.p_ckpt, device, args.use_log_lut)
    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    model.edge_encoder.to(device=device, dtype=torch.float16).eval()
    model.update(force_zero_thres=0.12)

    use_two_ec = (args.height * args.width) > (1280 * 720)
    model.set_use_two_entropy_coders(use_two_ec)
    i_net.set_use_two_entropy_coders(use_two_ec)

    frames_t, _ = load_yuv420_sequence(args.yuv, args.width, args.height, args.frames, device)
    pad_r, pad_b = AsymmetricDCVC.get_padding_size(args.height, args.width, 16)
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    model.clear_dpb()
    model.set_curr_poc(0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"width": args.width, "height": args.height, "frames": args.frames, "qp": args.qp, "use_log_lut": args.use_log_lut, "per_frame": []}
    times_ms = []

    for idx in range(args.frames):
        x_pad = replicate_pad(frames_t[idx].float(), pad_b, pad_r)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if idx == 0:
            enc = i_net.compress(x_pad, args.qp)
            sps = {"height": args.height, "width": args.width, "ec_part": 1 if use_two_ec else 0, "use_ada_i": 0}
            dec0 = i_net.decompress(enc["bit_stream"], sps, args.qp)
            model.clear_enc_dpb()
            model.add_enc_ref_frame(feature=None, frame=dec0["x_hat"].float())
            bs = enc["bit_stream"]
            y_sha = "I_FRAME"
            cqp = args.qp
        else:
            cqp = model.shift_qp(args.qp, index_map[idx % 8])
            enc = model.compress(x_pad, cqp, fp16_encoder=True)
            bs = enc["bit_stream"]
            y_np = enc["y_hat"].detach().cpu().float().numpy()
            y_sha = hashlib.sha256(y_np.tobytes()).hexdigest()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx > 0:
            times_ms.append(dt_ms)
        bin_name = f"frame_{idx:04d}.bin"
        (out_dir / bin_name).write_bytes(bs)
        manifest["per_frame"].append({"idx": idx, "qp": cqp, "bin": bin_name, "bytes": len(bs), "y_hat_sha256": y_sha, "ms": round(dt_ms, 2)})

    manifest["avg_p_enc_ms"] = round(float(np.mean(times_ms)), 2)
    manifest["avg_p_enc_fps"] = round(1000.0 / max(float(np.mean(times_ms)), 1e-6), 2)
    (out_dir / "edge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Edge Encode DONE] {args.frames}f -> {out_dir} | Avg P-frame: {manifest['avg_p_enc_ms']} ms ({manifest['avg_p_enc_fps']} FPS)")


@torch.no_grad()
def run_cloud_decode(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_customized_cuda_inference(False)
    in_dir = Path(args.in_dir)
    manifest = json.loads((in_dir / "edge_manifest.json").read_text(encoding="utf-8"))

    i_net = DMCI().to(device).eval()
    i_net.load_state_dict(get_state_dict(args.i_ckpt), strict=True)
    i_net.update(force_zero_thres=0.12)

    model = _build_pure_int16_model(args.ckpt, args.p_ckpt, device, manifest.get("use_log_lut", False))
    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    model.edge_encoder.to(device=device, dtype=torch.float32).eval()
    model.update(force_zero_thres=0.12)

    w, h = manifest["width"], manifest["height"]
    use_two_ec = (h * w) > (1280 * 720)
    model.set_use_two_entropy_coders(use_two_ec)
    i_net.set_use_two_entropy_coders(use_two_ec)
    _, raw_refs = load_yuv420_sequence(args.yuv, w, h, manifest["frames"], device)
    model.clear_dpb()
    model.set_curr_poc(0)

    psnrs, total_bits, mismatches = [], 0, 0
    for item in manifest["per_frame"]:
        idx, cqp = item["idx"], item["qp"]
        bs = (in_dir / item["bin"]).read_bytes()
        total_bits += len(bs) * 8
        sps = {"height": h, "width": w, "ec_part": 1 if use_two_ec else 0, "use_ada_i": 0}
        if idx == 0:
            dec = i_net.decompress(bs, sps, cqp)
            model.clear_dpb()
            model.add_ref_frame(None, dec["x_hat"].float())
            x_hat = dec["x_hat"][:, :, :h, :w]
        else:
            dec = model.decompress(bs, sps, cqp)
            x_hat = dec["x_hat"][:, :, :h, :w]
            y_sha = hashlib.sha256(dec["y_hat"].detach().cpu().float().numpy().tobytes()).hexdigest()
            if y_sha != item["y_hat_sha256"]:
                mismatches += 1
        p_all, _, _, _ = calc_yuv420_psnr(x_hat, raw_refs[idx])
        psnrs.append(p_all)

    bpp = total_bits / float(manifest["frames"] * w * h)
    print(f"[Cloud Decode DONE] Bit-Exact SHA256 Mismatches: {mismatches}/{manifest['frames']-1} | bpp={bpp:.5f} | PSNR={np.mean(psnrs):.2f} dB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["edge_encode", "cloud_decode"], required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--p_ckpt", type=str, default="./checkpoints/cvpr2025_video.pth.tar")
    p.add_argument("--i_ckpt", type=str, default="./checkpoints/cvpr2025_image.pth.tar")
    p.add_argument("--yuv", type=str, required=True)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--qp", type=int, default=32)
    p.add_argument("--use_log_lut", action="store_true")
    p.add_argument("--out_dir", type=str, default="./xavier_out")
    p.add_argument("--in_dir", type=str, default="./xavier_out")
    args = p.parse_args()
    if args.mode == "edge_encode":
        run_edge_encode(args)
    else:
        run_cloud_decode(args)


if __name__ == "__main__":
    main()
