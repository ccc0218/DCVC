# Copyright (c) AsymmetricDCVC Refactoring based on DCVC-RT (Microsoft Corporation).
# Licensed under the MIT License.

"""Evaluation, Complexity Profiling, and Real `.bin` Bitstream Testing for AsymmetricDCVC.

Features:
  1. Complexity profiling at 1920x1080 (via `thop` or `fvcore`, with fallback):
     reports Params (M), GMACs, GFLOPs for Original DCVC-RT Encoder, EdgeEncoder,
     CloudDecoder + RefinementNet, EdgeEncoder MACs reduction (%), and Asymmetric
     Compute Ratio (Cloud / Edge).
  2. Real `.bin` bitstream encoding (`EdgeEncoder` + frozen Entropy Model -> `.bin`)
     and decoding (`CloudDecoder` + `RefinementNet` -> reconstructed frames),
     reporting `bpp`, `PSNR (dB)`, `Encoder FPS`, and `Decoder FPS`.
  3. Cross-precision verification (`--fp16_encoder`): forces `EdgeEncoder` to run
     in `float16` while `CloudDecoder` (and Entropy Model) runs in `float32`,
     verifying zero bitstream crashes and bit-exact `y_hat` recovery.
  4. Fast 1-batch `1920x1080` `--sanity_check` verifying tensor alignment,
     strict freezing / gradient flow, `.bin` roundtrip, and MACs reduction.
"""

import argparse
import copy
import io
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

# Ensure compiled C++ rANS extension in src/cpp is importable if not pip-installed globally
_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from src.layers.cuda_inference import replicate_pad
from src.models.asymmetric_dcvc import (
    AsymmetricDCVC,
    set_customized_cuda_inference,
    teacher_encode_latent,
)
from src.models.image_model import DMCI
from src.models.video_model import DMC, g_ch_d, g_ch_y, g_ch_z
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
from src.utils.transforms import rgb2ycbcr, ycbcr2rgb, ycbcr420_to_444_np, yuv_444_to_420
from src.utils.video_reader import YUV420Reader


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate & profile AsymmetricDCVC (MACs/GFLOPs + real .bin coding)."
    )
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default="./checkpoints/cvpr2025_video.pth.tar",
        help="Path to official pretrained DCVC-RT video checkpoint (DMC).",
    )
    parser.add_argument(
        "--model_path_i",
        type=str,
        default="./checkpoints/cvpr2025_image.pth.tar",
        help="Path to official pretrained DCVC-RT intra checkpoint (DMCI) for frame 0.",
    )
    parser.add_argument(
        "--student_ckpt",
        type=str,
        default="",
        help="Optional trained AsymmetricDCVC student checkpoint (.pth) from train_asymmetric.py.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="",
        help="Optional directory of PNG/JPG frames for real video evaluation.",
    )
    parser.add_argument(
        "--yuv_path",
        type=str,
        default="",
        help="Optional path to a YUV420 sequence (.yuv) for real video evaluation.",
    )
    parser.add_argument("--width", type=int, default=1920, help="Frame width (default 1920).")
    parser.add_argument("--height", type=int, default=1080, help="Frame height (default 1080).")
    parser.add_argument("--frames", type=int, default=10, help="Number of frames to evaluate.")
    parser.add_argument("--qp", type=int, default=32, help="Base QP in [0, 63].")
    parser.add_argument("--intra_period", type=int, default=-1, help="Intra refresh period (-1 = first frame only).")
    parser.add_argument("--reset_interval", type=int, default=32, help="Feature adaptor reset interval.")
    parser.add_argument("--force_zero_thres", type=float, default=0.12, help="Gaussian zero-skip threshold.")
    parser.add_argument("--bin_path", type=str, default="", help="Path to write output .bin bitstream.")
    parser.add_argument("--output_json", type=str, default="", help="Optional path to save JSON report.")
    parser.add_argument("--channel_scale", type=float, default=0.5, help="EdgeEncoder channel ratio.")
    parser.add_argument("--refine_channels", type=int, default=32, help="RefinementNet hidden channels.")
    parser.add_argument("--refine_blocks", type=int, default=4, help="Number of NAFBlocks in RefinementNet.")
    parser.add_argument(
        "--fp16_encoder",
        action="store_true",
        help="Cross-precision test: run EdgeEncoder in float16 and CloudDecoder in float32.",
    )
    parser.add_argument(
        "--sanity_check",
        action="store_true",
        help="Run 1-batch 1920x1080 dummy verification (shapes, grads, freezing, .bin, MACs).",
    )
    parser.add_argument(
        "--skip_profile",
        action="store_true",
        help="Skip 1920x1080 MACs/GFLOPs profiling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device (`cuda` or `cpu`).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Profiling Wrappers (thop -> fvcore -> Built-in Exact PyTorch Hook Fallback)
# ---------------------------------------------------------------------------


class _OrigDMCEncoderWrapper(nn.Module):
    """Wraps official DCVC-RT `DMC` encoder path (adaptor_i + feature_extractor + encoder)."""

    def __init__(self, dmc: DMC, qp: int = 32):
        super().__init__()
        self.feature_adaptor_i = dmc.feature_adaptor_i
        self.feature_extractor = dmc.feature_extractor
        self.encoder = dmc.encoder
        self.register_buffer("q_encoder", dmc.q_encoder[qp : qp + 1].detach().clone())
        self.register_buffer("q_feature", dmc.q_feature[qp : qp + 1].detach().clone())

    def forward(self, x: torch.Tensor, ref_frame: torch.Tensor) -> torch.Tensor:
        feat = self.feature_adaptor_i(F.pixel_unshuffle(ref_frame, 8))
        ctx, _ = self.feature_extractor(feat, self.q_feature)
        return self.encoder.forward_torch(F.pixel_unshuffle(x, 8), ctx, self.q_encoder)


class _OrigDMCContextualOnlyWrapper(nn.Module):
    """Wraps official DCVC-RT `DMC.encoder` module alone."""

    def __init__(self, dmc: DMC, qp: int = 32):
        super().__init__()
        self.encoder = dmc.encoder
        self.register_buffer("q_encoder", dmc.q_encoder[qp : qp + 1].detach().clone())

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_torch(F.pixel_unshuffle(x, 8), ctx, self.q_encoder)


class _EdgeEncoderFullWrapper(nn.Module):
    """Wraps full `EdgeEncoder` (adaptor_i + edge_feature_extractor + edge_contextual_encoder)."""

    def __init__(self, model: AsymmetricDCVC, qp: int = 32):
        super().__init__()
        self.edge_encoder = model.edge_encoder
        self.qp = qp

    def forward(self, x: torch.Tensor, ref_frame: torch.Tensor) -> torch.Tensor:
        return self.edge_encoder(x, ref_frame=ref_frame, ref_feature=None, qp=self.qp)


class _EdgeContextualOnlyWrapper(nn.Module):
    """Wraps `EdgeContextualEncoder` alone."""

    def __init__(self, model: AsymmetricDCVC, qp: int = 32):
        super().__init__()
        self.encoder = model.edge_encoder.encoder
        self.register_buffer("q_encoder", model.edge_encoder.q_encoder[qp : qp + 1].detach().clone())

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, ctx, self.q_encoder)


class _CloudDecoderFullWrapper(nn.Module):
    """Wraps `CloudDecoder` (frozen DCVC-RT decoder + entropy prior) + `RefinementNet`."""

    def __init__(self, model: AsymmetricDCVC, qp: int = 32, include_refinement: bool = True):
        super().__init__()
        self.cloud_decoder = model.cloud_decoder
        self.qp = qp
        self.include_refinement = include_refinement

    def forward(
        self,
        y_hat: torch.Tensor,
        ref_frame: torch.Tensor,
        z_hat: torch.Tensor,
    ) -> torch.Tensor:
        ctx, ctx_t = self.cloud_decoder.extract_context(
            ref_frame=ref_frame,
            ref_feature=None,
            qp=self.qp,
            dtype=y_hat.dtype,
        )
        params = self.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t)
        _ = self.cloud_decoder.y_spatial_prior(torch.cat((y_hat, params), dim=1))
        q_dec = self.cloud_decoder.q_decoder[self.qp : self.qp + 1].to(dtype=y_hat.dtype)
        q_rec = self.cloud_decoder.q_recon[self.qp : self.qp + 1].to(dtype=y_hat.dtype)
        if getattr(self.cloud_decoder, "ctx_fusion", None) is not None:
            dummy_ctx_edge = torch.zeros(
                (ctx.shape[0], self.cloud_decoder.edge_ctx_channels, ctx.shape[2], ctx.shape[3]),
                device=ctx.device,
                dtype=ctx.dtype,
            )
            ctx = self.cloud_decoder.ctx_fusion(ctx, dummy_ctx_edge)
        feat = self.cloud_decoder.decoder.forward_torch(y_hat, ctx, q_dec)
        ref_mode = getattr(self.cloud_decoder, "refine_mode", "pixel")
        if ref_mode == "super_ltr":
            if self.include_refinement:
                feat, detail_delta = self.cloud_decoder.refinement_net(feat, self.qp)
                return self.cloud_decoder.recon_generation_net.forward_torch(feat, q_rec) + detail_delta
            return self.cloud_decoder.recon_generation_net.forward_torch(feat, q_rec)
        if ref_mode in ("feature", "wca_large"):
            if self.include_refinement:
                feat = self.cloud_decoder.refinement_net(feat, self.qp)
            return self.cloud_decoder.recon_generation_net.forward_torch(feat, q_rec)
        x_hat_raw = self.cloud_decoder.recon_generation_net.forward_torch(feat, q_rec)
        if self.include_refinement:
            return self.cloud_decoder.refinement_net(x_hat_raw)
        return x_hat_raw


def _count_macs_builtin(module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> float:
    """Exact fallback MACs counter for Conv2d / Linear if neither thop nor fvcore is installed."""
    macs_list: List[float] = []
    handles = []

    def conv_hook(mod: nn.Conv2d, _inp, out: torch.Tensor):
        # out: (B, Cout, Hout, Wout)
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        macs_list.append(float(b * c_out * h_out * w_out * c_in_per_group * k_h * k_w))

    def linear_hook(mod: nn.Linear, _inp, out: torch.Tensor):
        macs_list.append(float(out.numel() * mod.in_features))

    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for h in handles:
            h.remove()
    return sum(macs_list)


def _cleanup_thop_attrs(module: nn.Module) -> None:
    """Remove `total_ops` / `total_params` buffers injected by `thop.profile`."""
    for m in module.modules():
        for attr in ("total_ops", "total_params"):
            if attr in m._buffers:
                del m._buffers[attr]
            elif hasattr(m, attr):
                delattr(m, attr)


def profile_module_macs_params(
    module: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
) -> Tuple[float, int, str]:
    """Measure MACs and exact parameter count without polluting the source module.

    Prefers `thop`, then `fvcore`, then built-in exact PyTorch Conv2d/Linear hooks.
    Avoids `copy.deepcopy` so modules holding pybind11 `EntropyCoder` objects
    (e.g. `CloudDecoder` after `.update()`) profile cleanly.

    Returns:
        (macs, exact_num_params, profiler_backend_name)
    """
    exact_params = sum(p.numel() for p in module.parameters())
    module.eval()

    # 1. Try thop
    try:
        from thop import profile as thop_profile  # type: ignore

        with torch.no_grad():
            macs, _ = thop_profile(module, inputs=inputs, verbose=False)
        _cleanup_thop_attrs(module)
        return float(macs), exact_params, "thop"
    except Exception:
        _cleanup_thop_attrs(module)

    # 2. Try fvcore
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        with torch.no_grad():
            fca = FlopCountAnalysis(module, inputs)
            fca.unsupported_ops_warnings(False)
            fca.uncalled_modules_warnings(False)
            macs = float(fca.total())
        return macs, exact_params, "fvcore"
    except Exception:
        pass

    # 3. Built-in exact PyTorch hook counter
    macs = _count_macs_builtin(module, inputs)
    return float(macs), exact_params, "builtin-hooks"


def run_complexity_profile(
    student: AsymmetricDCVC,
    orig_dmc: DMC,
    height: int = 1080,
    width: int = 1920,
    qp: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Dict[str, float]]:
    """Profile Original Encoder, EdgeEncoder, and CloudDecoder + RefinementNet at 1920x1080."""
    set_customized_cuda_inference(False)
    pad_r, pad_b = AsymmetricDCVC.get_padding_size(height, width, 16)
    h_pad, w_pad = height + pad_b, width + pad_r

    # Profile in float32 on target device (without deepcopying C++ EntropyCoder handles)
    orig_edge_dtype = next(student.edge_encoder.parameters()).dtype
    student.edge_encoder.to(device=device, dtype=torch.float32).eval()
    student.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    orig_dmc.to(device=device, dtype=torch.float32).eval()
    student_f32 = student
    orig_f32 = orig_dmc

    x = torch.randn((1, 3, h_pad, w_pad), device=device, dtype=torch.float32)
    ref_frame = torch.randn((1, 3, h_pad, w_pad), device=device, dtype=torch.float32)
    ctx_orig = torch.randn((1, g_ch_d, h_pad // 8, w_pad // 8), device=device, dtype=torch.float32)
    ctx_edge_ch = (
        g_ch_d
        if getattr(student_f32.edge_encoder, "pretrained_edge_enc", False)
        else student_f32.edge_encoder.ch_d_edge
    )
    ctx_edge = torch.randn(
        (1, ctx_edge_ch, h_pad // 8, w_pad // 8),
        device=device,
        dtype=torch.float32,
    )
    y_hat = torch.randn((1, g_ch_y, h_pad // 16, w_pad // 16), device=device, dtype=torch.float32)
    z_pad_r, z_pad_b = AsymmetricDCVC.get_padding_size(h_pad // 16, w_pad // 16, 4)
    z_hat = torch.randn(
        (1, g_ch_z, (h_pad // 16 + z_pad_b) // 4, (w_pad // 16 + z_pad_r) // 4),
        device=device,
        dtype=torch.float32,
    )

    # 1. Original DMC Encoder (full path & contextual encoder only)
    orig_enc_full = _OrigDMCEncoderWrapper(orig_f32, qp=qp).to(device).eval()
    m_orig_full, p_orig_full, backend = profile_module_macs_params(orig_enc_full, (x, ref_frame))

    orig_enc_ctx = _OrigDMCContextualOnlyWrapper(orig_f32, qp=qp).to(device).eval()
    m_orig_ctx, p_orig_ctx, _ = profile_module_macs_params(orig_enc_ctx, (x, ctx_orig))

    # 2. EdgeEncoder (full path & contextual encoder only)
    edge_enc_full = _EdgeEncoderFullWrapper(student_f32, qp=qp).to(device).eval()
    m_edge_full, p_edge_full, _ = profile_module_macs_params(edge_enc_full, (x, ref_frame))

    edge_enc_ctx = _EdgeContextualOnlyWrapper(student_f32, qp=qp).to(device).eval()
    m_edge_ctx, p_edge_ctx, _ = profile_module_macs_params(edge_enc_ctx, (x, ctx_edge))

    # 3. CloudDecoder (base), RefinementNet (alone), and CloudDecoder + RefinementNet
    cloud_frozen = _CloudDecoderFullWrapper(student_f32, qp=qp, include_refinement=False).to(device).eval()
    m_cloud_frozen, _, _ = profile_module_macs_params(cloud_frozen, (y_hat, ref_frame, z_hat))
    p_cloud_frozen = sum(
        p.numel()
        for n, p in student_f32.cloud_decoder.named_parameters()
        if not n.startswith("refinement_net.")
    )

    if getattr(student_f32.cloud_decoder, "refine_mode", "pixel") in ("feature", "wca_large", "super_ltr"):
        feat_ref_in = torch.randn((1, g_ch_d, h_pad // 8, w_pad // 8), device=device, dtype=torch.float32)
        m_refine, p_refine, _ = profile_module_macs_params(
            student_f32.cloud_decoder.refinement_net, (feat_ref_in, qp)
        )
    else:
        m_refine, p_refine, _ = profile_module_macs_params(student_f32.cloud_decoder.refinement_net, (x,))

    cloud_total = _CloudDecoderFullWrapper(student_f32, qp=qp, include_refinement=True).to(device).eval()
    m_cloud_total, p_cloud_total, _ = profile_module_macs_params(cloud_total, (y_hat, ref_frame, z_hat))

    macs_reduction_full = (1.0 - m_edge_full / max(m_orig_full, 1.0)) * 100.0
    macs_reduction_ctx = (1.0 - m_edge_ctx / max(m_orig_ctx, 1.0)) * 100.0
    asym_ratio = m_cloud_total / max(m_edge_full, 1.0)

    # Restore original edge_encoder dtype
    student.edge_encoder.to(dtype=orig_edge_dtype)

    print("\n" + "=" * 88)
    print(
        f"Complexity Profile @ {width}x{height} (padded {w_pad}x{h_pad}) | Profiler: {backend}"
    )
    print("=" * 88)
    header = f"{'Module':<42} {'Params (M)':>11} {'GMACs':>12} {'GFLOPs':>12}"
    print(header)
    print("-" * 88)
    rows = [
        ("Original DMC Encoder (Full: FE + Enc)", p_orig_full, m_orig_full),
        ("Original DMC Encoder (Enc only)", p_orig_ctx, m_orig_ctx),
        ("EdgeEncoder (Full: EdgeFE + EdgeEnc)", p_edge_full, m_edge_full),
        ("EdgeEncoder (EdgeContextualEncoder only)", p_edge_ctx, m_edge_ctx),
        ("CloudDecoder (Frozen DCVC-RT Dec+Prior)", p_cloud_frozen, m_cloud_frozen),
        ("RefinementNet (4x NAFBlock)", p_refine, m_refine),
        ("CloudDecoder + RefinementNet (Total)", p_cloud_total, m_cloud_total),
    ]
    for label, p_cnt, m_cnt in rows:
        print(f"{label:<42} {p_cnt / 1e6:>11.3f} {m_cnt / 1e9:>12.2f} {2.0 * m_cnt / 1e9:>12.2f}")
    print("-" * 88)
    print(f"  EdgeEncoder MACs Reduction (Full Path)        : {macs_reduction_full:6.2f}%")
    print(f"  EdgeEncoder MACs Reduction (Encoder Only)     : {macs_reduction_ctx:6.2f}%")
    print(f"  Asymmetric Compute Ratio (Cloud / Edge MACs)  : {asym_ratio:6.2f}x")
    print("=" * 88)

    return {
        "profiler": backend,
        "resolution": f"{width}x{height}",
        "orig_encoder_full": {
            "params_m": p_orig_full / 1e6,
            "gmacs": m_orig_full / 1e9,
            "gflops": 2.0 * m_orig_full / 1e9,
        },
        "edge_encoder_full": {
            "params_m": p_edge_full / 1e6,
            "gmacs": m_edge_full / 1e9,
            "gflops": 2.0 * m_edge_full / 1e9,
        },
        "cloud_decoder_total": {
            "params_m": p_cloud_total / 1e6,
            "gmacs": m_cloud_total / 1e9,
            "gflops": 2.0 * m_cloud_total / 1e9,
        },
        "edge_macs_reduction_full_pct": macs_reduction_full,
        "edge_macs_reduction_enc_only_pct": macs_reduction_ctx,
        "asymmetric_compute_ratio": asym_ratio,
    }


# ---------------------------------------------------------------------------
# Real `.bin` Bitstream Evaluation (FP32 & Cross-Precision FP16 -> FP32)
# ---------------------------------------------------------------------------


def _load_video_frames(
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[dict], str, int, int]:
    """Load evaluation frames as YCbCr tensors `(1, 3, H, W)` in `[0, 1]`."""
    frames_ycbcr: List[torch.Tensor] = []
    raw_refs: List[dict] = []

    if args.yuv_path:
        reader = YUV420Reader(args.yuv_path, args.width, args.height)
        for _ in range(args.frames):
            y, uv = reader.read_one_frame()
            if y is None:
                break
            yuv444 = ycbcr420_to_444_np(y, uv)
            t = torch.from_numpy(yuv444).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0
            frames_ycbcr.append(t)
            raw_refs.append({"y": y[0], "u": uv[0], "v": uv[1]})
        reader.close()
        return frames_ycbcr, raw_refs, "yuv420", args.height, args.width

    if args.input_dir:
        folder = Path(args.input_dir)
        img_paths = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )[: args.frames]
        if not img_paths:
            raise RuntimeError(f"No image frames found under {folder}")
        h_out, w_out = 0, 0
        for p in img_paths:
            rgb_np = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
            _, h_out, w_out = rgb_np.shape
            rgb_t = torch.from_numpy(rgb_np).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0
            frames_ycbcr.append(rgb2ycbcr(rgb_t))
            raw_refs.append({"rgb": rgb_np})
        return frames_ycbcr, raw_refs, "png", h_out, w_out

    # Synthetic sequence (used by --sanity_check or standalone benchmark)
    torch.manual_seed(0)
    base = torch.rand((1, 3, args.height, args.width), device=device, dtype=torch.float32) * 0.8 + 0.1
    for i in range(max(2, args.frames)):
        # Small smooth temporal shift to simulate realistic P-frame correlation
        frame = torch.roll(base, shifts=i * 2, dims=-1)
        frames_ycbcr.append(frame)
        rgb_np = (
            torch.clamp(ycbcr2rgb(frame) * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()
        )
        raw_refs.append({"rgb": rgb_np})
    return frames_ycbcr, raw_refs, "synthetic", args.height, args.width


def _compute_frame_psnr(x_hat: torch.Tensor, raw_ref: dict, src_type: str, gt_ycbcr: torch.Tensor) -> float:
    if src_type == "yuv420":
        y_rec, uv_rec = yuv_444_to_420(x_hat)
        y_rec = torch.clamp(y_rec * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()[0]
        uv_rec = torch.clamp(uv_rec * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()
        psnr_y = calc_psnr(raw_ref["y"], y_rec)
        psnr_u = calc_psnr(raw_ref["u"], uv_rec[0])
        psnr_v = calc_psnr(raw_ref["v"], uv_rec[1])
        return (6.0 * psnr_y + psnr_u + psnr_v) / 8.0
    if src_type == "png":
        rgb_rec = ycbcr2rgb(x_hat)
        rgb_rec = torch.clamp(rgb_rec * 255.0, 0.0, 255.0).squeeze(0).cpu().numpy()
        return calc_psnr(raw_ref["rgb"], rgb_rec)
    # Synthetic: direct MSE PSNR on [0, 1] tensor
    mse = F.mse_loss(x_hat.float(), gt_ycbcr.float()).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def evaluate_bitstream(
    model: AsymmetricDCVC,
    i_frame_net: Optional[DMCI],
    frames_ycbcr: List[torch.Tensor],
    raw_refs: List[dict],
    src_type: str,
    pic_height: int,
    pic_width: int,
    qp: int,
    intra_period: int = -1,
    reset_interval: int = 32,
    force_zero_thres: Optional[float] = 0.12,
    fp16_encoder: bool = False,
    bin_path: str = "",
) -> Dict[str, float]:
    """Execute full `.bin` encode -> write -> read -> decode evaluation."""
    set_customized_cuda_inference(False)
    device = next(model.cloud_decoder.parameters()).device

    # Ensure CloudDecoder (and Entropy Model + RefinementNet) is strictly float32
    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    if fp16_encoder:
        model.edge_encoder.to(device=device, dtype=torch.float16).eval()
    else:
        model.edge_encoder.to(device=device, dtype=torch.float32).eval()

    model.update(force_zero_thres=force_zero_thres)
    use_two_ec = (pic_height * pic_width) > (1280 * 720)
    model.set_use_two_entropy_coders(use_two_ec)

    if i_frame_net is not None:
        i_frame_net.to(device=device, dtype=torch.float32).eval()
        i_frame_net.update(force_zero_thres=force_zero_thres)
        i_frame_net.set_use_two_entropy_coders(use_two_ec)

    pad_r, pad_b = AsymmetricDCVC.get_padding_size(pic_height, pic_width, 16)
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]

    # ---------- 1. Encoding Pass -> .bin Bitstream ----------
    output_buff = io.BytesIO()
    sps_helper = SPSHelper()
    model.clear_dpb()
    model.set_curr_poc(0)

    enc_y_hats: Dict[int, torch.Tensor] = {}
    enc_times: List[float] = []
    coded_frame_indices: List[int] = []
    last_qp = qp

    # If no DMCI is provided, frame 0 serves as the uncoded reference frame in DPB
    if i_frame_net is None:
        ref0 = replicate_pad(frames_ycbcr[0].to(dtype=torch.float32), pad_b, pad_r)
        model.add_enc_ref_frame(feature=None, frame=ref0)
        start_idx = 1
    else:
        start_idx = 0

    for idx in range(start_idx, len(frames_ycbcr)):
        x = frames_ycbcr[idx].to(device=device, dtype=torch.float32)
        x_padded = replicate_pad(x, pad_b, pad_r)

        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        is_i_frame = (i_frame_net is not None) and (
            idx == 0 or (intra_period > 0 and idx % intra_period == 0)
        )
        if is_i_frame:
            curr_qp = qp
            sps = {
                "sps_id": -1,
                "height": pic_height,
                "width": pic_width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": 0,
            }
            encoded = i_frame_net.compress(x_padded, curr_qp)
            model.clear_enc_dpb()
            model.add_enc_ref_frame(feature=None, frame=encoded["x_hat"].to(dtype=torch.float32))
        else:
            fa_idx = index_map[idx % 8]
            if reset_interval > 0 and idx % reset_interval == 1 and idx > start_idx:
                use_ada_i = 1
                model.prepare_feature_adaptor_i(last_qp)
            else:
                use_ada_i = 0
            curr_qp = model.shift_qp(qp, fa_idx)
            sps = {
                "sps_id": -1,
                "height": pic_height,
                "width": pic_width,
                "ec_part": 1 if use_two_ec else 0,
                "use_ada_i": use_ada_i,
            }
            encoded = model.compress(x_padded, curr_qp, fp16_encoder=fp16_encoder)
            enc_y_hats[idx] = encoded["y_hat"].detach().cpu()
            last_qp = curr_qp

        sps_id, sps_new = sps_helper.get_sps_id(sps)
        sps["sps_id"] = sps_id
        if sps_new:
            write_sps(output_buff, sps)
        write_ip(output_buff, is_i_frame, sps_id, curr_qp, encoded["bit_stream"])

        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        enc_times.append(time.perf_counter() - t0)
        coded_frame_indices.append(idx)

    # Write actual `.bin` file to disk (or temp file) and read back
    cleanup_tmp = False
    if not bin_path:
        tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
        bin_path = tmp.name
        tmp.close()
        cleanup_tmp = True
    else:
        parent = os.path.dirname(bin_path)
        if parent:
            create_folder(parent)

    raw_bytes = output_buff.getvalue()
    output_buff.close()
    with open(bin_path, "wb") as f:
        f.write(raw_bytes)
    total_bytes = os.path.getsize(bin_path)

    # ---------- 2. Decoding Pass <- .bin Bitstream (Strictly Float32 CloudDecoder) ----------
    with open(bin_path, "rb") as f:
        input_buff = io.BytesIO(f.read())

    if cleanup_tmp and os.path.exists(bin_path):
        os.remove(bin_path)

    sps_helper_dec = SPSHelper()
    model.clear_dec_dpb()
    model.cloud_decoder.set_curr_poc(0)
    if i_frame_net is None:
        ref0 = replicate_pad(frames_ycbcr[0].to(dtype=torch.float32), pad_b, pad_r)
        model.add_dec_ref_frame(feature=None, frame=ref0)

    dec_times: List[float] = []
    psnr_refined_list: List[float] = []
    psnr_raw_list: List[float] = []
    max_y_hat_diff = 0.0

    for idx in coded_frame_indices:
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()

        header = read_header(input_buff)
        while header["nal_type"] == NalType.NAL_SPS:
            sps = read_sps_remaining(input_buff, header["sps_id"])
            sps_helper_dec.add_sps_by_id(sps)
            header = read_header(input_buff)

        sps = sps_helper_dec.get_sps_by_id(header["sps_id"])
        dec_qp, bit_stream = read_ip_remaining(input_buff)

        if header["nal_type"] == NalType.NAL_I:
            assert i_frame_net is not None
            decoded = i_frame_net.decompress(bit_stream, sps, dec_qp)
            model.clear_dec_dpb()
            model.add_dec_ref_frame(feature=None, frame=decoded["x_hat"].to(dtype=torch.float32))
            x_hat_refined = decoded["x_hat"][:, :, :pic_height, :pic_width]
            x_hat_raw = x_hat_refined
        else:
            if sps["use_ada_i"]:
                model.reset_dec_ref_feature()
            decoded = model.decompress(bit_stream, sps, dec_qp)
            x_hat_refined = decoded["x_hat"][:, :, :pic_height, :pic_width]
            x_hat_raw = decoded["x_hat_raw"][:, :, :pic_height, :pic_width]
            if idx in enc_y_hats:
                diff = (decoded["y_hat"].cpu() - enc_y_hats[idx]).abs().max().item()
                max_y_hat_diff = max(max_y_hat_diff, diff)

        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        dec_times.append(time.perf_counter() - t0)

        psnr_refined_list.append(
            _compute_frame_psnr(x_hat_refined, raw_refs[idx], src_type, frames_ycbcr[idx])
        )
        psnr_raw_list.append(
            _compute_frame_psnr(x_hat_raw, raw_refs[idx], src_type, frames_ycbcr[idx])
        )

    input_buff.close()

    num_coded = len(coded_frame_indices)
    bpp = (total_bytes * 8.0) / float(num_coded * pic_height * pic_width)
    avg_enc_time = sum(enc_times) / max(1, len(enc_times))
    avg_dec_time = sum(dec_times) / max(1, len(dec_times))
    enc_fps = 1.0 / max(avg_enc_time, 1e-9)
    dec_fps = 1.0 / max(avg_dec_time, 1e-9)

    return {
        "num_coded_frames": num_coded,
        "total_bytes": total_bytes,
        "bpp": bpp,
        "psnr_db": sum(psnr_refined_list) / max(1, len(psnr_refined_list)),
        "psnr_raw_db": sum(psnr_raw_list) / max(1, len(psnr_raw_list)),
        "encoder_fps": enc_fps,
        "decoder_fps": dec_fps,
        "avg_enc_ms": avg_enc_time * 1000.0,
        "avg_dec_ms": avg_dec_time * 1000.0,
        "max_y_hat_abs_diff": max_y_hat_diff,
        "fp16_encoder": fp16_encoder,
    }


# ---------------------------------------------------------------------------
# Comprehensive 1-Batch 1920x1080 Sanity Check
# ---------------------------------------------------------------------------


def run_sanity_check(
    student: AsymmetricDCVC,
    orig_dmc: DMC,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """Verify shape alignment, gradient & freezing integrity, .bin roundtrip, and MACs."""
    set_customized_cuda_inference(False)
    H, W = 1080, 1920
    pad_r, pad_b = AsymmetricDCVC.get_padding_size(H, W, 16)
    H_pad, W_pad = H + pad_b, W + pad_r

    print("=" * 88)
    print(f"[Sanity Check] AsymmetricDCVC 1-Batch {W}x{H} (padded {W_pad}x{H_pad}) on {device}")
    print("=" * 88)

    # ---- Check 1: Latent y Shape Alignment vs Official DCVC-RT ----
    x_dummy = torch.rand((1, 3, H, W), device=device, dtype=torch.float32)
    ref_dummy = torch.rand((1, 3, H, W), device=device, dtype=torch.float32)
    x_pad = replicate_pad(x_dummy, pad_b, pad_r)
    ref_pad = replicate_pad(ref_dummy, pad_b, pad_r)

    student.eval()
    orig_dmc.eval()
    with torch.no_grad():
        t_out = teacher_encode_latent(orig_dmc, x_dummy, ref_frame=ref_dummy, qp=args.qp)
        y_teacher = t_out["y_teacher"]
        y_student = student.edge_encoder(x_pad, ref_frame=ref_pad, qp=args.qp)

    assert y_student.shape == y_teacher.shape, (
        f"Latent shape mismatch! EdgeEncoder={tuple(y_student.shape)} vs "
        f"Original DMC={tuple(y_teacher.shape)}"
    )
    print(
        f"[PASS 1/4] Latent y Shape Alignment: EdgeEncoder {tuple(y_student.shape)} == "
        f"Original DCVC-RT {tuple(y_teacher.shape)}"
    )

    # ---- Check 2: Gradient Flow & Strict CloudDecoder Freezing ----
    student.train()
    student.zero_grad(set_to_none=True)
    amp_enabled = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        # Step A: ref_frame path (trains feature_adaptor_i)
        out_a = student(x_dummy, ref_frame=ref_dummy, ref_feature=None, qp=args.qp, use_noise=True)
        # Step B: ref_feature path (trains feature_adaptor_p)
        out_b = student(
            x_dummy,
            ref_frame=None,
            ref_feature=out_a["feature"].detach(),
            qp=args.qp,
            use_noise=True,
        )

    loss_kd = F.mse_loss(out_a["y"].float(), y_teacher.float()) + 0.1 * F.mse_loss(
        out_a["x_hat"].float(), x_dummy.float()
    )
    loss_rd = out_b["bpp"].float() + 800.0 * F.mse_loss(out_b["x_hat"].float(), x_dummy.float())
    (loss_kd + loss_rd).backward()

    frozen_checked = 0
    for name, param in student.frozen_named_parameters():
        assert not param.requires_grad, f"Frozen param requires_grad=True: {name}"
        assert param.grad is None, f"Frozen param received gradient: {name}"
        frozen_checked += 1

    trainable_checked = 0
    for name, param in list(student.edge_encoder.named_parameters()) + list(
        student.cloud_decoder.refinement_net.named_parameters()
    ):
        assert param.requires_grad, f"Trainable param frozen unexpectedly: {name}"
        assert param.grad is not None, f"Trainable param missing grad: {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad in: {name}"
        trainable_checked += 1

    student.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[PASS 2/4] Autograd & Freeze Integrity: "
        f"{trainable_checked} trainable params ALL have finite grads | "
        f"{frozen_checked} frozen CloudDecoder params ALL have grad=None"
    )

    # ---- Check 3: Real `.bin` Bitstream Roundtrip (FP32 + Cross-Precision FP16->FP32) ----
    student.eval()
    frames_syn = [ref_dummy, x_dummy]
    raw_refs_syn = [{}, {}]
    modes = [False, True]
    try:
        for use_fp16 in modes:
            mode_tag = "FP16 EdgeEncoder -> FP32 CloudDecoder" if use_fp16 else "FP32 -> FP32"
            res = evaluate_bitstream(
                model=student,
                i_frame_net=None,
                frames_ycbcr=frames_syn,
                raw_refs=raw_refs_syn,
                src_type="synthetic",
                pic_height=H,
                pic_width=W,
                qp=args.qp,
                force_zero_thres=args.force_zero_thres,
                fp16_encoder=use_fp16,
            )
            assert res["max_y_hat_abs_diff"] == 0.0, (
                f"Bitstream mismatch in {mode_tag}! max_y_hat_diff={res['max_y_hat_abs_diff']}"
            )
            print(
                f"[PASS 3/4] Real .bin Roundtrip ({mode_tag}): "
                f"bytes={res['total_bytes']} | bpp={res['bpp']:.5f} | "
                f"PSNR={res['psnr_db']:.2f} dB | max|dy_hat|={res['max_y_hat_abs_diff']:.1e} | "
                f"Enc={res['encoder_fps']:.1f} FPS | Dec={res['decoder_fps']:.1f} FPS"
            )
    except ImportError as exc:
        print(
            f"[WARN 3/4] Skipping real rANS .bin coding test (MLCodec_extensions_cpp not built): {exc}"
        )

    # ---- Check 4: 1920x1080 MACs & Asymmetric Ratio Profile ----
    if not args.skip_profile:
        prof = run_complexity_profile(
            student=student,
            orig_dmc=orig_dmc,
            height=H,
            width=W,
            qp=args.qp,
            device=device,
        )
        print(
            f"[PASS 4/4] 1920x1080 MACs Profile Complete | "
            f"EdgeEncoder MACs Reduction = {prof['edge_macs_reduction_full_pct']:.2f}% | "
            f"Cloud/Edge Ratio = {prof['asymmetric_compute_ratio']:.2f}x"
        )


def main() -> None:
    args = parse_args()
    if args.force_zero_thres is not None and args.force_zero_thres < 0:
        args.force_zero_thres = None
    set_customized_cuda_inference(False)
    device = torch.device(args.device)

    # Build Student (AsymmetricDCVC) and Original Teacher (DMC)
    student = AsymmetricDCVC(
        channel_scale=args.channel_scale,
        refine_channels=args.refine_channels,
        refine_blocks=args.refine_blocks,
    )
    orig_dmc = DMC()

    if args.pretrained_ckpt and os.path.isfile(args.pretrained_ckpt):
        print(f"[Init] Loading official DCVC-RT DMC checkpoint: {args.pretrained_ckpt}")
        sd = get_state_dict(args.pretrained_ckpt)
        student.load_pretrained_dmc(sd, warm_start_qp=True)
        orig_dmc.load_state_dict(sd, strict=True)
    else:
        print(f"[Warn] Pretrained DMC checkpoint not found at '{args.pretrained_ckpt}'; using random weights.")

    if args.student_ckpt:
        print(f"[Init] Loading trained AsymmetricDCVC student weights: {args.student_ckpt}")
        ckpt = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
        if "student" in ckpt:
            student.load_student_state_dict(ckpt["student"])
        else:
            student.load_student_state_dict(ckpt)

    student = student.to(device).eval()
    orig_dmc = orig_dmc.to(device).eval()

    if args.sanity_check:
        run_sanity_check(student, orig_dmc, args, device)
        return

    report: Dict[str, object] = {}

    if not args.skip_profile:
        report["complexity"] = run_complexity_profile(
            student=student,
            orig_dmc=orig_dmc,
            height=args.height,
            width=args.width,
            qp=args.qp,
            device=device,
        )

    # Optional I-frame model for real multi-frame coding
    # Note: official DMCI.compress() uses torch.cuda.Event/Stream directly (CUDA only).
    i_frame_net = None
    if args.model_path_i and os.path.isfile(args.model_path_i):
        if device.type == "cuda":
            print(f"[Init] Loading official DCVC-RT DMCI intra checkpoint: {args.model_path_i}")
            i_frame_net = DMCI()
            i_frame_net.load_state_dict(get_state_dict(args.model_path_i), strict=True)
            i_frame_net = i_frame_net.to(device).eval()
        else:
            print(
                "[Warn] Official DMCI.compress() requires CUDA events/streams; "
                "falling back to raw frame-0 reference for CPU P-frame evaluation."
            )

    frames_ycbcr, raw_refs, src_type, h_eval, w_eval = _load_video_frames(args, device)
    mode_desc = (
        "Cross-Precision (FP16 EdgeEncoder -> FP32 CloudDecoder)"
        if args.fp16_encoder
        else "Standard (FP32 EdgeEncoder -> FP32 CloudDecoder)"
    )
    print(
        f"\n[Eval] Running real .bin evaluation on {len(frames_ycbcr)} frames "
        f"({w_eval}x{h_eval}, src={src_type}, QP={args.qp}) | Mode: {mode_desc}"
    )

    eval_res = evaluate_bitstream(
        model=student,
        i_frame_net=i_frame_net,
        frames_ycbcr=frames_ycbcr,
        raw_refs=raw_refs,
        src_type=src_type,
        pic_height=h_eval,
        pic_width=w_eval,
        qp=args.qp,
        intra_period=args.intra_period,
        reset_interval=args.reset_interval,
        force_zero_thres=args.force_zero_thres,
        fp16_encoder=args.fp16_encoder,
        bin_path=args.bin_path,
    )
    report["bitstream_eval"] = eval_res

    print("=" * 88)
    print(f"Bitstream Evaluation Summary ({mode_desc})")
    print("-" * 88)
    print(f"  Coded Frames          : {eval_res['num_coded_frames']}")
    print(f"  Bitstream Size        : {eval_res['total_bytes']} bytes")
    print(f"  Average bpp           : {eval_res['bpp']:.6f} bpp")
    print(f"  PSNR (Refined)        : {eval_res['psnr_db']:.4f} dB")
    print(f"  PSNR (Raw Frozen Dec) : {eval_res['psnr_raw_db']:.4f} dB")
    print(f"  Encoder FPS           : {eval_res['encoder_fps']:.2f} FPS ({eval_res['avg_enc_ms']:.2f} ms/frame)")
    print(f"  Decoder FPS           : {eval_res['decoder_fps']:.2f} FPS ({eval_res['avg_dec_ms']:.2f} ms/frame)")
    print(f"  Max |y_hat_dec - enc| : {eval_res['max_y_hat_abs_diff']:.2e} (0.0 = bit-exact)")
    print("=" * 88)

    if args.output_json:
        parent = os.path.dirname(args.output_json)
        if parent:
            create_folder(parent)
        with open(args.output_json, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        print(f"[Eval] Saved evaluation report to: {args.output_json}")


if __name__ == "__main__":
    main()
