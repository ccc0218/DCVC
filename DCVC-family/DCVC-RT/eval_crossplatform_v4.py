#!/usr/bin/env python3
"""Cross-Platform Perturbation Ablation & Jetson Xavier NX ONNX Export Suite (v.4).

Produces publishable Thesis Chapter 4/5 verification tables:
  1. Unprotected FP16 (v.3.3) under simulated ARM-vs-x86 FP16 rounding drift (+-5e-4)
     on entropy parameters -> proves rANS catastrophic desynchronization (max|dy_hat| >> 0).
  2. Naive INT8 PTQ (v.3.3 without QAT) -> measures PTQ PSNR degradation.
  3. Asymmetric_DCVC-RT_v.4 (LSQ W8A8 INT8 QAT Edge + Deterministic INT16 K=512 / 64-Scale
     Cross-Platform Boundary) under identical +-5e-4 cross-platform drift -> proves
     max|dy_hat| == 0.0 (100% bit-exact rANS stability) + QAT PSNR recovery.
  4. Exports clean static-1080p ONNX of EdgeContextualEncoder ready for Jetson Xavier NX
     TensorRT (`trtexec --onnx=... --int8`).
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from benchmark_multi_dataset import load_asymmetric_model
from benchmark_thesis import calc_yuv420_psnr, eval_asymmetric_qp, load_yuv420_sequence
from src.layers.cuda_inference import replicate_pad, round_and_to_int8
from src.models.asymmetric_dcvc import AsymmetricDCVC, set_customized_cuda_inference, torch_ops_context
from src.models.image_model import DMCI
from src.models.quant_crossplatform import apply_lsq_int8_qat, strip_lsq_for_onnx
from src.utils.common import get_state_dict


@torch.no_grad()
def eval_cross_platform_drift(
    model: AsymmetricDCVC,
    i_net: DMCI,
    frames_t: List[torch.Tensor],
    raw_refs: List[Dict[str, np.ndarray]],
    width: int,
    height: int,
    qp: int = 32,
    drift_eps: float = 5e-4,
) -> Dict[str, float]:
    """Simulate ARM (Xavier NX) Edge -> x86 (RTX 5090) Cloud floating-point drift of magnitude `drift_eps`."""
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
            # Edge compress with simulated ARM-vs-x86 ULP drift (+-drift_eps) on ctx_t_light
            with torch_ops_context():
                model.edge_encoder.set_light_loop_dtype(torch.float32)
                ref = model.enc_dpb[0]
                ctx_edge, ctx_t_light = model.edge_encoder.extract_light_context(
                    ref_frame=ref.frame, ref_feature=ref.feature, qp=curr_qp, dtype=torch.float32
                )
                # Inject simulated cross-platform ARM/x86 FP rounding drift on Edge
                noise = torch.empty_like(ctx_t_light).uniform_(-drift_eps, drift_eps, generator=rng)
                ctx_t_edge_drifted = ctx_t_light + noise

                model.edge_encoder.encoder.to(dtype=torch.float16)
                model.edge_encoder.q_encoder.data = model.edge_encoder.q_encoder.data.to(dtype=torch.float16)
                q_enc = model.edge_encoder.q_encoder[curr_qp : curr_qp + 1].to(device=device, dtype=torch.float16)
                y = model.edge_encoder.encoder(
                    x_pad.to(dtype=torch.float16), ctx_edge.to(dtype=torch.float16), q_enc
                ).to(dtype=torch.float32)

                hyper_inp = model.cloud_decoder.pad_for_y(y)
                z = model.cloud_decoder.hyper_encoder(hyper_inp)
                z_hat, z_hat_write = round_and_to_int8(z)

                if model.cloud_decoder.det_boundary is not None:
                    ctx_t_ent = model.cloud_decoder.det_boundary.quantize_ctx(ctx_t_edge_drifted)
                else:
                    ctx_t_ent = ctx_t_edge_drifted

                params = model.cloud_decoder._snap_params_det(
                    model.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t_ent)
                )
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

            # Cloud x86 decode (clean un-perturbed ctx_t_light!)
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
        "drift_eps": drift_eps,
        "bpp": total_bits / float(len(frames_t) * width * height),
        "psnr_db": float(np.mean(psnrs)),
        "max_y_hat_abs_diff": float(max_y_diff),
        "mismatched_frames": int(mismatched_frames),
        "total_p_frames": len(frames_t) - 1,
    }


def export_jetson_onnx(model: AsymmetricDCVC, out_dir: Path) -> str:
    """Export EdgeContextualEncoder (1080p static shape) to ONNX for Jetson Xavier NX TensorRT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "edge_contextual_encoder_v4_int8qat_1080p.onnx"

    class _EdgeEncExport(torch.nn.Module):
        def __init__(self, edge_enc):
            super().__init__()
            self.encoder = copy.deepcopy(edge_enc.encoder).cpu().float().eval()
            strip_lsq_for_onnx(self.encoder)
            self.register_buffer("q_enc_q32", edge_enc.q_encoder[32:33].detach().cpu().float().clone())

        def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
            return self.encoder(x, ctx, self.q_enc_q32)

    exporter = _EdgeEncExport(model.edge_encoder)
    dummy_x = torch.zeros((1, 3, 1088, 1920), dtype=torch.float32)
    dummy_ctx = torch.zeros((1, 128, 136, 240), dtype=torch.float32)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v33_ckpt", type=str, required=True)
    parser.add_argument("--v4_ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./experiments/Asymmetric_DCVC-RT_v.4")
    parser.add_argument("--export_dir", type=str, default="./exports/Asymmetric_DCVC-RT_v.4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_customized_cuda_inference(False)
    dmc_sd = get_state_dict("./checkpoints/cvpr2025_video.pth.tar")
    dmci_sd = get_state_dict("./checkpoints/cvpr2025_image.pth.tar")
    i_net = DMCI().to(device).eval()
    i_net.load_state_dict(dmci_sd, strict=True)

    yuv_path = "/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv"
    frames_t, raw_refs = load_yuv420_sequence(yuv_path, 1920, 1080, 32, device)

    m_v33 = load_asymmetric_model(args.v33_ckpt, dmc_sd, device)
    m_v4 = load_asymmetric_model(args.v4_ckpt, dmc_sd, device)

    # 1. Clean FP16 baseline (v.3.3, drift=0) vs Drifted unprotected FP16 (v.3.3, drift=5e-4)
    res_v33_clean = eval_cross_platform_drift(m_v33, i_net, frames_t, raw_refs, 1920, 1080, qp=32, drift_eps=0.0)
    res_v33_drift = eval_cross_platform_drift(m_v33, i_net, frames_t, raw_refs, 1920, 1080, qp=32, drift_eps=5e-4)

    # 2. Naive INT8 PTQ (wrap v.3.3 EdgeContextualEncoder in LSQ INT8 with zero fine-tuning)
    m_ptq = load_asymmetric_model(args.v33_ckpt, dmc_sd, device)
    apply_lsq_int8_qat(m_ptq.edge_encoder.encoder, w_bits=8, a_bits=8)
    m_ptq = m_ptq.to(device).eval()
    res_ptq_clean = eval_cross_platform_drift(m_ptq, i_net, frames_t, raw_refs, 1920, 1080, qp=32, drift_eps=0.0)

    # 3. Our v.4 (LSQ INT8 QAT + Deterministic INT16/64-Scale Boundary) clean & under identical 5e-4 drift
    res_v4_clean = eval_cross_platform_drift(m_v4, i_net, frames_t, raw_refs, 1920, 1080, qp=32, drift_eps=0.0)
    res_v4_drift = eval_cross_platform_drift(m_v4, i_net, frames_t, raw_refs, 1920, 1080, qp=32, drift_eps=5e-4)

    # 4. Export Jetson Xavier NX ONNX
    onnx_path = export_jetson_onnx(m_v4, Path(args.export_dir))
    onnx_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    report = {
        "sequence": "Kimono_1920x1080 (32f, QP=32)",
        "ablation": {
            "v3.3_fp16_same_platform_no_drift": res_v33_clean,
            "v3.3_fp16_unprotected_cross_platform_5e-4": res_v33_drift,
            "v3.3_naive_int8_ptq_no_qat": res_ptq_clean,
            "v4_int8_lsq_qat_det_boundary_no_drift": res_v4_clean,
            "v4_int8_lsq_qat_det_boundary_cross_platform_5e-4": res_v4_drift,
        },
        "jetson_xavier_nx_onnx": {
            "path": onnx_path,
            "size_mb": round(onnx_mb, 3),
            "trtexec_cmd": f"trtexec --onnx={os.path.basename(onnx_path)} --int8 --fp16 --workspace=2048 --saveEngine=edge_enc_v4_int8.engine",
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "Asymmetric_DCVC-RT_v.4_crossplatform_ablation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Cross-Platform & INT8 QAT Ablation (Kimono 1080p, 32f, QP=32) ===")
    print(f"{'Configuration':48s} | {'bpp':>8s} | {'PSNR(dB)':>8s} | {'max|dy|':>9s} | {'ErrFrames':>9s}")
    print("-" * 92)
    for k, v in report["ablation"].items():
        print(f"{k:48s} | {v['bpp']:8.5f} | {v['psnr_db']:8.2f} | {v['max_y_hat_abs_diff']:9.2e} | {v['mismatched_frames']:3d}/{v['total_p_frames']:<2d}")
    print(f"\n[ONNX Export] {onnx_path} ({onnx_mb:.2f} MB)")


if __name__ == "__main__":
    main()
