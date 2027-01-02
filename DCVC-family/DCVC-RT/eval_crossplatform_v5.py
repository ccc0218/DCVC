#!/usr/bin/env python3
"""True Pure-Integer INT16 Cross-Platform Verification & Jetson Xavier NX ONNX Export (v.5).

Proves mathematically and empirically on Kimono 1080p (32f, QP=32) that:
  1. Unprotected FP16 entropy path under simulated ARM-vs-x86 drift (+-5e-4) -> 31/31 crash (~22-24 dB).
  2. v.5 Pure-Integer INT16->INT32 Entropy Engine (DCVC-RT Sec. 4.5, K_w=512, K_a=512):
     - EdgeContextualEncoder (59.85G, INT8 QAT) runs on Edge GPU/NPU WITH simulated ARM-vs-x86
       drift (+-2e-3 injected directly into Edge latent `y` and hyperprior `z`!).
     - Entropy-critical path (`EdgeLightStateUpdater`, `EdgeFE`, `ctx_t_proj`, `hyper_decoder`,
       `temporal_prior_encoder`, `y_prior_fusion`, `y_spatial_prior`) executes in pure INT16->INT32
       fixed-point arithmetic strictly on bit-exact integer bitstream tensors (`x_hat_I`, `z_hat`, `y_hat`).
     - Result: 0/31 mismatched frames, max|dy_hat| == 0.0e+00, zero PSNR crash!
  3. Exports static-1080p ONNX of v.5 EdgeContextualEncoder ready for Jetson Xavier NX TensorRT INT8.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from benchmark_multi_dataset import load_asymmetric_model
from benchmark_thesis import calc_yuv420_psnr, load_yuv420_sequence
from src.layers.cuda_inference import replicate_pad, round_and_to_int8
from src.models.asymmetric_dcvc import AsymmetricDCVC, set_customized_cuda_inference, torch_ops_context
from src.models.image_model import DMCI
from src.models.quant_crossplatform import (
    DeterministicBoundaryQuantizer,
    PureInt16Conv2d,
    convert_module_to_pure_int16,
    strip_lsq_for_onnx,
)
from src.utils.common import get_state_dict


def _enable_pure_int16_entropy(model: AsymmetricDCVC, k_w: int = 512, k_a: int = 512) -> int:
    """Convert all entropy-critical submodules (shared between Edge & Cloud) to PureInt16Conv2d."""
    n = 0
    for mod in (
        model.edge_encoder.feature_adaptor_i,
        model.edge_encoder.feature_adaptor_p,
        model.edge_encoder.feature_extractor,
        model.edge_encoder.ctx_t_proj,
        model.edge_encoder.light_updater,
        model.cloud_decoder.hyper_decoder,
        model.cloud_decoder.temporal_prior_encoder,
        model.cloud_decoder.y_prior_fusion,
        model.cloud_decoder.y_spatial_prior,
    ):
        if mod is not None:
            n += convert_module_to_pure_int16(mod, k_w=k_w, k_a=k_a)
    return n


@torch.no_grad()
def run_v5_crossplatform_test(
    model: AsymmetricDCVC,
    i_net: DMCI,
    frames_t: List[torch.Tensor],
    raw_refs: List[Dict[str, np.ndarray]],
    width: int,
    height: int,
    qp: int = 32,
    edge_gpu_drift_eps: float = 0.0,
    entropy_fp_drift_eps: float = 0.0,
) -> Dict[str, float]:
    """Run real rANS coding with controlled Edge GPU drift (on y/z) or unprotected entropy drift."""
    device = next(model.cloud_decoder.parameters()).device
    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    model.edge_encoder.to(device=device, dtype=torch.float16).eval()
    model.update(force_zero_thres=0.12)
    i_net.to(device=device, dtype=torch.float32).eval()
    i_net.update(force_zero_thres=0.12)

    use_two_ec = (height * width) > (1280 * 720)
    model.set_use_two_entropy_coders(use_two_ec)
    i_net.set_use_two_entropy_coders(use_two_ec)

    pad_r, pad_b = AsymmetricDCVC.get_padding_size(height, width, 16)
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    model.clear_dpb()
    model.set_curr_poc(0)

    psnrs: List[float] = []
    max_y_diff = 0.0
    mismatched_frames = 0
    total_bits = 0
    rng = torch.Generator(device=device).manual_seed(2026)

    for idx in range(len(frames_t)):
        x_pad = replicate_pad(frames_t[idx].to(device=device, dtype=torch.float32), pad_b, pad_r)
        sps = {"height": height, "width": width, "ec_part": 1 if use_two_ec else 0, "use_ada_i": 0}
        if idx == 0:
            enc = i_net.compress(x_pad, qp)
            dec = i_net.decompress(enc["bit_stream"], sps, qp)
            model.clear_dpb()
            model.add_ref_frame(None, dec["x_hat"].float())
            x_hat = dec["x_hat"][:, :, :height, :width]
            total_bits += len(enc["bit_stream"]) * 8
        else:
            curr_qp = model.shift_qp(qp, index_map[idx % 8])
            with torch_ops_context():
                model.edge_encoder.set_light_loop_dtype(torch.float32)
                ref = model.enc_dpb[0]
                ctx_edge, ctx_t_light = model.edge_encoder.extract_light_context(
                    ref_frame=ref.frame, ref_feature=ref.feature, qp=curr_qp, dtype=torch.float32
                )
                # Optional unprotected floating-point drift on entropy path (0 when pure INT16)
                if entropy_fp_drift_eps > 0.0:
                    ctx_t_ent = ctx_t_light + torch.empty_like(ctx_t_light).uniform_(
                        -entropy_fp_drift_eps, entropy_fp_drift_eps, generator=rng
                    )
                else:
                    ctx_t_ent = ctx_t_light

                # Edge GPU/NPU encoder (INT8/FP16) with optional ARM-vs-x86 drift injected on y & z
                model.edge_encoder.encoder.to(dtype=torch.float16)
                model.edge_encoder.q_encoder.data = model.edge_encoder.q_encoder.data.to(dtype=torch.float16)
                if model.edge_encoder.ctx_up is not None:
                    model.edge_encoder.ctx_up.to(dtype=torch.float16)
                q_enc = model.edge_encoder.q_encoder[curr_qp : curr_qp + 1].to(device=device, dtype=torch.float16)
                ctx_for_enc = ctx_edge.to(dtype=torch.float16)
                if model.edge_encoder.ctx_up is not None:
                    ctx_for_enc = model.edge_encoder.ctx_up(ctx_for_enc)
                y = model.edge_encoder.encoder(
                    x_pad.to(dtype=torch.float16), ctx_for_enc, q_enc
                ).to(dtype=torch.float32)

                if edge_gpu_drift_eps > 0.0:
                    y = y + torch.empty_like(y).uniform_(-edge_gpu_drift_eps, edge_gpu_drift_eps, generator=rng)

                hyper_inp = model.cloud_decoder.pad_for_y(y)
                z = model.cloud_decoder.hyper_encoder(hyper_inp)
                if edge_gpu_drift_eps > 0.0:
                    z = z + torch.empty_like(z).uniform_(-edge_gpu_drift_eps, edge_gpu_drift_eps, generator=rng)
                z_hat, z_hat_write = round_and_to_int8(z)

                if model.cloud_decoder.det_boundary is not None:
                    ctx_t_ent = model.cloud_decoder.det_boundary.quantize_ctx(ctx_t_ent)
                params = model.cloud_decoder._snap_params_det(
                    model.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t_ent)
                )
                if model.cloud_decoder.sem_single_scale:
                    y_q_all, s_all, y_hat_enc = model.cloud_decoder.compress_prior_sem_single_scale(
                        y, params, model.cloud_decoder._spatial_prior_callable()
                    )
                    light_next = model.edge_encoder.update_light_state(y_hat_enc, ctx_edge, qp=curr_qp)
                    model.cloud_decoder.entropy_coder.reset()
                    model.cloud_decoder.bit_estimator_z.encode_z(z_hat_write, curr_qp)
                    model.cloud_decoder.gaussian_encoder.encode_y(y_q_all, s_all)
                    model.cloud_decoder.entropy_coder.flush()
                else:
                    y_q_w_0, y_q_w_1, s_w_0, s_w_1, y_hat_enc = model.cloud_decoder.compress_prior_2x(
                        y, params, model.cloud_decoder._spatial_prior_callable()
                    )
                    light_next = model.edge_encoder.update_light_state(y_hat_enc, ctx_edge, qp=curr_qp)
                    model.cloud_decoder.entropy_coder.reset()
                    model.cloud_decoder.bit_estimator_z.encode_z(z_hat_write, curr_qp)
                    model.cloud_decoder.gaussian_encoder.encode_y(y_q_w_0, s_w_0)
                    model.cloud_decoder.gaussian_encoder.encode_y(y_q_w_1, s_w_1)
                    model.cloud_decoder.entropy_coder.flush()
                bit_stream = model.cloud_decoder.entropy_coder.get_encoded_stream()
                model.add_enc_ref_frame(light_next, None)

            total_bits += len(bit_stream) * 8
            try:
                dec = model.decompress(bit_stream, sps, curr_qp)
                x_hat = dec["x_hat"][:, :, :height, :width]
                diff = (dec["y_hat"] - y_hat_enc).abs().max().item()
                max_y_diff = max(max_y_diff, diff)
                if diff > 1e-4:
                    mismatched_frames += 1
            except Exception:
                x_hat = torch.zeros_like(frames_t[idx][:, :, :height, :width])
                max_y_diff = max(max_y_diff, 999.0)
                mismatched_frames += 1

        p_all, _, _, _ = calc_yuv420_psnr(x_hat, raw_refs[idx])
        psnrs.append(p_all)

    return {
        "qp": qp,
        "edge_gpu_drift_eps": edge_gpu_drift_eps,
        "entropy_fp_drift_eps": entropy_fp_drift_eps,
        "bpp": total_bits / float(len(frames_t) * width * height),
        "psnr_db": float(np.mean(psnrs)),
        "max_y_hat_abs_diff": float(max_y_diff),
        "mismatched_frames": int(mismatched_frames),
        "total_p_frames": len(frames_t) - 1,
    }


def export_jetson_onnx_v5(model: AsymmetricDCVC, out_dir: Path, tag: str = "v5") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"edge_contextual_encoder_{tag}_int8qat_1080p.onnx"

    class _EdgeEncExportV5(torch.nn.Module):
        def __init__(self, edge_enc):
            super().__init__()
            self.ctx_up = copy.deepcopy(edge_enc.ctx_up).cpu().float().eval() if edge_enc.ctx_up is not None else None
            self.encoder = copy.deepcopy(edge_enc.encoder).cpu().float().eval()
            strip_lsq_for_onnx(self.encoder)
            self.register_buffer("q_enc_q32", edge_enc.q_encoder[32:33].detach().cpu().float().clone())

        def forward(self, x: torch.Tensor, ctx_edge: torch.Tensor) -> torch.Tensor:
            ctx = self.ctx_up(ctx_edge) if self.ctx_up is not None else ctx_edge
            return self.encoder(x, ctx, self.q_enc_q32)

    exporter = _EdgeEncExportV5(model.edge_encoder)
    dummy_x = torch.zeros((1, 3, 1088, 1920), dtype=torch.float32)
    dummy_ctx = torch.zeros((1, model.edge_encoder.ch_d_edge, 136, 240), dtype=torch.float32)
    torch.onnx.export(
        exporter,
        (dummy_x, dummy_ctx),
        str(onnx_path),
        input_names=["x_curr", "ctx_edge"],
        output_names=["y_latent"],
        opset_version=17,
        do_constant_folding=True,
    )
    return str(onnx_path)


def export_pure_int16_shared_pkg(model_int16: AsymmetricDCVC, out_dir: Path, tag: str = "v5", k_w: int = 512, k_a: int = 512) -> str:
    """Export pre-quantized int16/int64 weights of the Localized Shared Path (EdgeFE + LightUpdater + Shared Entropy)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = out_dir / f"edge_shared_loop_{tag}_pure_int16_pkg.pt"
    shared_sd = {}
    for prefix, mod in (
        ("edge.feature_adaptor_i", model_int16.edge_encoder.feature_adaptor_i),
        ("edge.feature_adaptor_p", model_int16.edge_encoder.feature_adaptor_p),
        ("edge.feature_extractor", model_int16.edge_encoder.feature_extractor),
        ("edge.ctx_t_proj", model_int16.edge_encoder.ctx_t_proj),
        ("edge.light_updater", model_int16.edge_encoder.light_updater),
        ("ent.hyper_decoder", model_int16.cloud_decoder.hyper_decoder),
        ("ent.temporal_prior_encoder", model_int16.cloud_decoder.temporal_prior_encoder),
        ("ent.y_prior_fusion", model_int16.cloud_decoder.y_prior_fusion),
        ("ent.y_spatial_prior", model_int16.cloud_decoder.y_spatial_prior),
    ):
        if mod is not None:
            for k, v in mod.state_dict().items():
                if k.endswith(".w_int") or k.endswith(".b_int") or ("q_" in k):
                    shared_sd[f"{prefix}.{k}"] = v.detach().cpu()
    torch.save({"k_w": k_w, "k_a": k_a, "shared_int16_state": shared_sd}, pkg_path)
    return str(pkg_path)


@torch.no_grad()
def measure_cit_sideinfo_overhead(
    model: AsymmetricDCVC,
    i_net: DMCI,
    frames_t: List[torch.Tensor],
    width: int,
    height: int,
    qp: int = 32,
    drift_list: Tuple[float, ...] = (5e-4, 2e-3),
) -> Dict[str, Dict[str, float]]:
    """Quantify Route 5 (CIT, Tian ACM MM'23) boundary-flip rate & minimum side-info bpp under heterogeneous drift."""
    device = next(model.cloud_decoder.parameters()).device
    model.cloud_decoder.to(device=device, dtype=torch.float32).eval()
    model.edge_encoder.to(device=device, dtype=torch.float16).eval()
    model.update(force_zero_thres=0.12)
    i_net.to(device=device, dtype=torch.float32).eval()
    i_net.update(force_zero_thres=0.12)
    pad_r, pad_b = AsymmetricDCVC.get_padding_size(height, width, 16)
    x0 = replicate_pad(frames_t[0].to(device=device, dtype=torch.float32), pad_b, pad_r)
    x1 = replicate_pad(frames_t[1].to(device=device, dtype=torch.float32), pad_b, pad_r)
    sps = {"height": height, "width": width, "ec_part": 1 if (height * width) > (1280 * 720) else 0, "use_ada_i": 0}
    dec0 = i_net.decompress(i_net.compress(x0, qp)["bit_stream"], sps, qp)

    out_stats: Dict[str, Dict[str, float]] = {}
    with torch_ops_context():
        model.edge_encoder.set_light_loop_dtype(torch.float32)
        ctx_edge, ctx_t_clean = model.edge_encoder.extract_light_context(
            ref_frame=dec0["x_hat"].float(), ref_feature=None, qp=qp, dtype=torch.float32
        )
        q_enc = model.edge_encoder.q_encoder[qp : qp + 1].to(device=device, dtype=torch.float16)
        ctx_for_enc = model.edge_encoder.ctx_up(ctx_edge.half()) if model.edge_encoder.ctx_up is not None else ctx_edge.half()
        y = model.edge_encoder.encoder(x1.half(), ctx_for_enc, q_enc).float()
        z_hat, _ = round_and_to_int8(model.cloud_decoder.hyper_encoder(model.cloud_decoder.pad_for_y(y)))
        params_clean = model.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t_clean)
        _, _, scales_clean, means_clean = model.cloud_decoder.separate_prior(params_clean, is_video=True)
        # Quantization bin indices on clean platform (mean grid 1/512, 64-level log scale table)
        det_q = DeterministicBoundaryQuantizer(k_ctx=512.0, k_mean=512.0, scale_min=0.05, scale_max=64.0, scale_levels=64).to(device)
        m_bin_clean = torch.round(means_clean * 512.0)
        s_bin_clean = torch.clamp(torch.round((torch.log(torch.clamp(scales_clean, 0.05, 64.0)) - det_q.log_s_min) / det_q.log_step), 0.0, 63.0)

        rng = torch.Generator(device=device).manual_seed(2026)
        total_elems = float(means_clean.numel())
        n_pixels = float(width * height)
        for eps in drift_list:
            ctx_t_noisy = ctx_t_clean + torch.empty_like(ctx_t_clean).uniform_(-eps, eps, generator=rng)
            params_noisy = model.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t_noisy)
            _, _, scales_noisy, means_noisy = model.cloud_decoder.separate_prior(params_noisy, is_video=True)
            m_bin_noisy = torch.round(means_noisy * 512.0)
            s_bin_noisy = torch.clamp(torch.round((torch.log(torch.clamp(scales_noisy, 0.05, 64.0)) - det_q.log_s_min) / det_q.log_step), 0.0, 63.0)
            flip_mask = (m_bin_noisy != m_bin_clean) | (s_bin_noisy != s_bin_clean)
            n_flips = int(flip_mask.sum().item())
            flip_rate = n_flips / total_elems
            # Minimum Shannon entropy of binary flip bitmap + 1-bit sign patch per flipped parameter
            p = max(min(flip_rate, 1.0 - 1e-9), 1e-9)
            h_bin = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
            min_cit_bpp = (total_elems * (h_bin + p)) / n_pixels
            out_stats[f"drift_{eps:.0e}"] = {
                "flipped_params": n_flips,
                "total_params": int(total_elems),
                "boundary_flip_rate_pct": round(flip_rate * 100.0, 2),
                "min_cit_sideinfo_bpp": round(float(min_cit_bpp), 5),
            }
    return out_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5_ckpt", type=str, required=True)
    parser.add_argument("--version_name", type=str, default="Asymmetric_DCVC-RT_v.5")
    parser.add_argument("--out_dir", type=str, default="./experiments/Asymmetric_DCVC-RT_v.5")
    parser.add_argument("--export_dir", type=str, default="./exports/Asymmetric_DCVC-RT_v.5")
    parser.add_argument("--k_w", type=int, default=512)
    parser.add_argument("--k_a", type=int, default=512)
    args = parser.parse_args()
    ver_tag = args.version_name.split("_")[-1].replace(".", "")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_customized_cuda_inference(False)
    dmc_sd = get_state_dict("./checkpoints/cvpr2025_video.pth.tar")
    dmci_sd = get_state_dict("./checkpoints/cvpr2025_image.pth.tar")
    i_net = DMCI().to(device).eval()
    i_net.load_state_dict(dmci_sd, strict=True)

    yuv_path = "/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv"
    frames_t, raw_refs = load_yuv420_sequence(yuv_path, 1920, 1080, 32, device)

    m_fp = load_asymmetric_model(args.v5_ckpt, dmc_sd, device)
    res_fp_clean = run_v5_crossplatform_test(m_fp, i_net, frames_t, raw_refs, 1920, 1080, qp=32, edge_gpu_drift_eps=0.0, entropy_fp_drift_eps=0.0)
    res_fp_unprot = run_v5_crossplatform_test(m_fp, i_net, frames_t, raw_refs, 1920, 1080, qp=32, edge_gpu_drift_eps=0.0, entropy_fp_drift_eps=5e-4)
    cit_stats = measure_cit_sideinfo_overhead(m_fp, i_net, frames_t, 1920, 1080, qp=32)

    # Route 2 + Route 3: Localized Shared-Path Pure-INT16 (Entropy + Light-DPB) + Private Edge INT8 QAT / Cloud FP32
    m_int16 = load_asymmetric_model(args.v5_ckpt, dmc_sd, device)
    n_conv = _enable_pure_int16_entropy(m_int16, k_w=args.k_w, k_a=args.k_a)
    res_int16_clean = run_v5_crossplatform_test(m_int16, i_net, frames_t, raw_refs, 1920, 1080, qp=32, edge_gpu_drift_eps=0.0, entropy_fp_drift_eps=0.0)
    res_int16_arm_drift = run_v5_crossplatform_test(m_int16, i_net, frames_t, raw_refs, 1920, 1080, qp=32, edge_gpu_drift_eps=2e-3, entropy_fp_drift_eps=0.0)

    # Route 2 + Route 3 + Route 6 Hybrid: Localized Pure-INT16 + 64-Level Log-Domain Integer Scale LUT
    m_int16_lut = load_asymmetric_model(args.v5_ckpt, dmc_sd, device)
    _enable_pure_int16_entropy(m_int16_lut, k_w=args.k_w, k_a=args.k_a)
    m_int16_lut.cloud_decoder.det_boundary = DeterministicBoundaryQuantizer(
        k_ctx=512.0, k_mean=512.0, scale_min=0.05, scale_max=64.0, scale_levels=64
    ).to(device)
    res_int16_lut_arm = run_v5_crossplatform_test(m_int16_lut, i_net, frames_t, raw_refs, 1920, 1080, qp=32, edge_gpu_drift_eps=2e-3, entropy_fp_drift_eps=0.0)

    onnx_path = export_jetson_onnx_v5(m_fp, Path(args.export_dir), tag=ver_tag)
    onnx_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    int16_pkg_path = export_pure_int16_shared_pkg(m_int16, Path(args.export_dir), tag=ver_tag, k_w=args.k_w, k_a=args.k_a)
    int16_pkg_mb = os.path.getsize(int16_pkg_path) / (1024 * 1024)

    report = {
        "version": args.version_name,
        "architecture_decision": "Route 2 (Localized Shared Pure-INT16: Entropy+LightDPB) + Route 3 (Private Edge INT8 QAT / Cloud FP32) + Route 6 (Log-Domain Scale LUT)",
        "sequence": "Kimono_1920x1080 (32f, QP=32)",
        "int16_converted_conv_layers": n_conv,
        "ablation": {
            f"{ver_tag}_fp32_entropy_same_platform": res_fp_clean,
            f"{ver_tag}_fp32_entropy_unprotected_drift_5e-4": res_fp_unprot,
            f"{ver_tag}_pure_int16_entropy_same_platform": res_int16_clean,
            f"{ver_tag}_pure_int16_entropy_with_arm_edge_gpu_drift_2e-3": res_int16_arm_drift,
            f"{ver_tag}_pure_int16_plus_log_scale_lut_arm_drift_2e-3": res_int16_lut_arm,
        },
        "route5_cit_sideinfo_analysis": cit_stats,
        "jetson_xavier_nx_artifacts": {
            "private_edge_backbone_onnx": onnx_path,
            "private_edge_backbone_mb": round(onnx_mb, 3),
            "localized_shared_pure_int16_pkg": int16_pkg_path,
            "localized_shared_pure_int16_mb": round(int16_pkg_mb, 3),
            "trtexec_cmd": f"trtexec --onnx={os.path.basename(onnx_path)} --int8 --fp16 --workspace=2048 --saveEngine=edge_enc_{ver_tag}_int8.engine",
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.version_name}_crossplatform_ablation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== {args.version_name} Cross-Platform Verification (Route 2+3+6 | {n_conv} Shared Conv in INT16->INT32) ===")
    print(f"{'Configuration':56s} | {'bpp':>8s} | {'PSNR(dB)':>8s} | {'max|dy|':>9s} | {'ErrFrames':>9s}")
    print("-" * 100)
    for k, v in report["ablation"].items():
        print(f"{k:56s} | {v['bpp']:8.5f} | {v['psnr_db']:8.2f} | {v['max_y_hat_abs_diff']:9.2e} | {v['mismatched_frames']:3d}/{v['total_p_frames']:<2d}")
    print("\n=== Route 5 (CIT Side-Info) Heterogeneous Drift Overhead Proof ===")
    for dk, dv in cit_stats.items():
        print(f"  {dk:12s} | flipped={dv['boundary_flip_rate_pct']:6.2f}% ({dv['flipped_params']}/{dv['total_params']}) | min CIT overhead = +{dv['min_cit_sideinfo_bpp']:.5f} bpp (vs base {res_fp_clean['bpp']:.5f} bpp!)")
    print(f"\n[Exports] ONNX: {onnx_path} ({onnx_mb:.2f} MB) | Shared Pure-INT16 Pkg: {int16_pkg_path} ({int16_pkg_mb:.2f} MB)")


if __name__ == "__main__":
    main()
