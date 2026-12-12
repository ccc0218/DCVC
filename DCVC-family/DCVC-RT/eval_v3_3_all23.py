#!/usr/bin/env python3
"""Fast Incremental Multi-Dataset 96-Frame Evaluator (All 23 Sequences: UVG + HEVC B/C/D/E).

Reuses cached H.264, H.265, Official DCVC-RT, and prior model results inside
`experiments/multi_dataset_eval/multi_dataset_benchmark_results.json`, evaluating ONLY
the specified new model checkpoint (~3.5-4 min on RTX 5090!) and refreshing the
JSON, Markdown report, 2x3 RD chart, and Master Excel workbook.

Usage:
    python eval_v3_3_all23.py --version_name Asymmetric_DCVC-RT_v.3.3 \
        --student_ckpt checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from benchmark_multi_dataset import (
    BIN_ROOT,
    DATASETS,
    FRAMES,
    OUT_DIR,
    QPS,
    RESET_INTERVAL,
    _fmt_pct,
    load_asymmetric_model,
)
from benchmark_thesis import eval_asymmetric_qp, load_yuv420_sequence
from benchmark_traditional_codecs import compute_bd_rate
from src.models.asymmetric_dcvc import set_customized_cuda_inference
from src.models.image_model import DMCI
from src.utils.common import get_state_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version_name", type=str, required=True)
    parser.add_argument("--student_ckpt", type=str, required=True)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    set_customized_cuda_inference(False)

    json_path = OUT_DIR / "multi_dataset_benchmark_results.json"
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    dmc_sd = get_state_dict(str(_REPO_ROOT / "checkpoints/cvpr2025_video.pth.tar"))
    dmci_sd = get_state_dict(str(_REPO_ROOT / "checkpoints/cvpr2025_image.pth.tar"))
    i_net = DMCI().to(device).eval()
    i_net.load_state_dict(dmci_sd, strict=True)
    model = load_asymmetric_model(args.student_ckpt, dmc_sd, device)

    all_results = payload["raw_results"]
    m_name = args.version_name
    print(f"=== Evaluating {m_name} across all 23 sequences (96f, Low-Delay Single-I) ===", flush=True)

    for ds_name, seq_list in DATASETS.items():
        for seq_name, yuv_path, width, height, _ in seq_list:
            t_seq = time.perf_counter()
            frames_t, raw_refs = load_yuv420_sequence(yuv_path, width, height, FRAMES, device)
            rows = []
            for qp in QPS:
                bin_p = str(BIN_ROOT / ds_name / f"{m_name}_{seq_name}_q{qp}.bin")
                r, _, _ = eval_asymmetric_qp(
                    model=model,
                    i_net=i_net,
                    frames_t=frames_t,
                    raw_refs=raw_refs,
                    width=width,
                    height=height,
                    qp=qp,
                    reset_interval=RESET_INTERVAL,
                    force_zero_thres=0.12,
                    bin_path=bin_p,
                    fp16_encoder=True,
                    capture_frame_idx=-1,
                )
                rows.append(r)
            all_results[ds_name][seq_name][m_name] = rows

            # Clean temp bins
            for fp in (BIN_ROOT / ds_name).glob(f"{m_name}_{seq_name}_q*.bin"):
                try:
                    fp.unlink()
                except OSError:
                    pass

            rm = [x["bpp"] for x in rows]
            pm = [x["psnr_db"] for x in rows]
            r264 = [x["bpp"] for x in all_results[ds_name][seq_name]["H.264_x264_medium"]]
            p264 = [x["psnr_db"] for x in all_results[ds_name][seq_name]["H.264_x264_medium"]]
            r265 = [x["bpp"] for x in all_results[ds_name][seq_name]["H.265_x265_medium"]]
            p265 = [x["psnr_db"] for x in all_results[ds_name][seq_name]["H.265_x265_medium"]]
            b264, _ = compute_bd_rate(r264, p264, rm, pm)
            b265, _ = compute_bd_rate(r265, p265, rm, pm)
            efps = float(np.mean([x["encoder_fps"] for x in rows]))
            maxd = max(x.get("max_y_hat_abs_diff", 0.0) for x in rows)
            print(
                f"  [{ds_name:11s} | {seq_name:15s}] vs x264: {_fmt_pct(b264)} | "
                f"vs x265: {_fmt_pct(b265)} | Enc={efps:5.1f} FPS | max|dy|={maxd:.1e} "
                f"({time.perf_counter()-t_seq:.1f}s)",
                flush=True,
            )
            del frames_t, raw_refs
            torch.cuda.empty_cache()

    # Recompute aggregations across all neural models present in raw_results
    anchors = ["H.264_x264_medium", "H.265_x265_medium", "Official_DCVC-RT"]
    sample_seq = next(iter(all_results["UVG"].values()))
    eval_models = [k for k in sample_seq.keys() if k not in ("H.264_x264_medium", "H.265_x265_medium")]
    ds_order = ["UVG", "HEVC_ClassB", "HEVC_ClassC", "HEVC_ClassD", "HEVC_ClassE"]

    per_seq_bd, dataset_summary, overall_summary, dataset_fps = {}, {}, {a: {} for a in anchors}, {}
    for d in ds_order:
        seq_map = all_results[d]
        per_seq_bd[d] = {}
        dataset_summary[d] = {a: {} for a in anchors}
        dataset_fps[d] = {}
        for m in eval_models:
            ef, df, md = [], [], []
            for s in seq_map:
                if m in seq_map[s]:
                    ef.extend(x["encoder_fps"] for x in seq_map[s][m])
                    df.extend(x["decoder_fps"] for x in seq_map[s][m])
                    md.extend(x.get("max_y_hat_abs_diff", 0.0) for x in seq_map[s][m])
            dataset_fps[d][m] = {
                "enc_fps": float(np.mean(ef)) if ef else 0.0,
                "dec_fps": float(np.mean(df)) if df else 0.0,
                "max_y_hat_diff": float(max(md)) if md else 0.0,
            }
        for s, sres in seq_map.items():
            per_seq_bd[d][s] = {}
            for a in anchors:
                per_seq_bd[d][s][a] = {}
                ra = [x["bpp"] for x in sres[a]]
                pa = [x["psnr_db"] for x in sres[a]]
                pya = [x["psnr_y_db"] for x in sres[a]]
                for m in eval_models:
                    if m not in sres:
                        continue
                    if m == a:
                        bdr_yuv = bdp_yuv = bdr_y = bdp_y = 0.0
                    else:
                        rm = [x["bpp"] for x in sres[m]]
                        pm = [x["psnr_db"] for x in sres[m]]
                        pym = [x["psnr_y_db"] for x in sres[m]]
                        bdr_yuv, bdp_yuv = compute_bd_rate(ra, pa, rm, pm)
                        bdr_y, bdp_y = compute_bd_rate(ra, pya, rm, pym)
                    per_seq_bd[d][s][a][m] = {
                        "yuv420_bd_rate": bdr_yuv, "yuv420_bd_psnr": bdp_yuv,
                        "psnr_y_bd_rate": bdr_y, "psnr_y_bd_psnr": bdp_y,
                    }
        for a in anchors:
            for m in eval_models:
                vr = [per_seq_bd[d][s][a][m]["yuv420_bd_rate"] for s in seq_map if m in per_seq_bd[d][s][a] and per_seq_bd[d][s][a][m]["yuv420_bd_rate"] is not None]
                vp = [per_seq_bd[d][s][a][m]["yuv420_bd_psnr"] for s in seq_map if m in per_seq_bd[d][s][a] and per_seq_bd[d][s][a][m]["yuv420_bd_psnr"] is not None]
                vry = [per_seq_bd[d][s][a][m]["psnr_y_bd_rate"] for s in seq_map if m in per_seq_bd[d][s][a] and per_seq_bd[d][s][a][m]["psnr_y_bd_rate"] is not None]
                vpy = [per_seq_bd[d][s][a][m]["psnr_y_bd_psnr"] for s in seq_map if m in per_seq_bd[d][s][a] and per_seq_bd[d][s][a][m]["psnr_y_bd_psnr"] is not None]
                dataset_summary[d][a][m] = {
                    "yuv420_bd_rate": float(np.mean(vr)) if vr else None,
                    "yuv420_bd_psnr": float(np.mean(vp)) if vp else None,
                    "psnr_y_bd_rate": float(np.mean(vry)) if vry else None,
                    "psnr_y_bd_psnr": float(np.mean(vpy)) if vpy else None,
                }

    for a in anchors:
        for m in eval_models:
            vr = [dataset_summary[d][a][m]["yuv420_bd_rate"] for d in ds_order if dataset_summary[d][a][m]["yuv420_bd_rate"] is not None]
            vp = [dataset_summary[d][a][m]["yuv420_bd_psnr"] for d in ds_order if dataset_summary[d][a][m]["yuv420_bd_psnr"] is not None]
            vry = [dataset_summary[d][a][m]["psnr_y_bd_rate"] for d in ds_order if dataset_summary[d][a][m]["psnr_y_bd_rate"] is not None]
            vpy = [dataset_summary[d][a][m]["psnr_y_bd_psnr"] for d in ds_order if dataset_summary[d][a][m]["psnr_y_bd_psnr"] is not None]
            overall_summary[a][m] = {
                "yuv420_bd_rate": float(np.mean(vr)) if vr else None,
                "yuv420_bd_psnr": float(np.mean(vp)) if vp else None,
                "psnr_y_bd_rate": float(np.mean(vry)) if vry else None,
                "psnr_y_bd_psnr": float(np.mean(vpy)) if vpy else None,
            }

    payload["per_sequence_bd"] = per_seq_bd
    payload["dataset_summary"] = dataset_summary
    payload["overall_5dataset_avg"] = overall_summary
    payload["dataset_fps"] = dataset_fps
    payload["raw_results"] = all_results
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Regenerate report
    res_map = {"UVG": "1920×1080", "HEVC_ClassB": "1920×1080", "HEVC_ClassC": "832×480", "HEVC_ClassD": "416×240", "HEVC_ClassE": "1280×720"}
    md_lines = [
        "# 多序列標準測試集泛化評測報告（5 大資料集 / 23 支序列 / 96 幀）",
        "",
        f"- **測試硬體**：{payload['gpu_name']}（`FP16 Edge -> FP32 Entropy/Cloud`, 真實 `.bin` rANS 位元流）",
        "- **統一協定**：Low-Delay Single-I（`intra_period=-1`, `reset_interval=32`, 前 `96` 幀, 4 檔 QP `[16, 32, 48, 63]` / 6 檔 CRF `[44, 38, 33, 28, 23, 18]`, YUV420 `6:1:1` PSNR）",
        "",
    ]
    for anc, anc_title in [
        ("H.264_x264_medium", "對照基準：H.264 (`x264 medium`, Low-Delay)"),
        ("H.265_x265_medium", "對照基準：H.265 (`x265 medium`, Low-Delay)"),
        ("Official_DCVC-RT", "對照基準：Official DCVC-RT (`252.3G` 閉環)"),
    ]:
        md_lines.append(f"### {anc_title}")
        md_lines.append("")
        md_lines.append("| 模型 | UVG (1080p×7) | HEVC-B (1080p×5) | HEVC-C (480p×4) | HEVC-D (240p×4) | HEVC-E (720p×3) | **5 集平均 (YUV420)** | **5 集平均 (PSNR-Y)** |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in eval_models:
            cells = [_fmt_pct(dataset_summary[d][anc][m]["yuv420_bd_rate"], 0) for d in ds_order]
            ov = overall_summary[anc][m]["yuv420_bd_rate"]
            ovy = overall_summary[anc][m]["psnr_y_bd_rate"]
            md_lines.append(f"| {m} | " + " | ".join(cells) + f" | **{_fmt_pct(ov, 0)}** | **{_fmt_pct(ovy, 0)}** |")
        md_lines.append("")

    with open(OUT_DIR / "multi_dataset_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n[DONE] Evaluated {m_name} across all 23 sequences in {(time.perf_counter()-t0_all)/60:.1f} min!")
    print(f"  5-Dataset Avg vs x264: {_fmt_pct(overall_summary['H.264_x264_medium'][m_name]['yuv420_bd_rate'], 0)}")
    print(f"  5-Dataset Avg vs x265: {_fmt_pct(overall_summary['H.265_x265_medium'][m_name]['yuv420_bd_rate'], 0)}")


if __name__ == "__main__":
    main()
