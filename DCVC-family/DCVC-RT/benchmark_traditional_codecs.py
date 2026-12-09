#!/usr/bin/env python3
"""Fair low-delay H.264 (x264) & H.265 (x265) benchmark on Kimono 1080p (32 frames).

Matches DCVC-RT & AsymmetricDCVC evaluation conditions:
  - Input: Kimono_1920x1080_24.yuv, 32 frames, YUV420 8-bit
  - Low-delay, single intra-frame (bframes=0, keyint=9999, intra-period=-1)
  - Actual compressed elementary bitstream (.264 / .265) file size -> exact bpp
  - Decoded back to raw YUV420 via ffmpeg -> exact YUV420 6:1:1 PSNR & PSNR-Y/U/V
  - Computes BD-Rate / BD-PSNR of Official DCVC-RT, v.1, v.2 vs H.264 & H.265
  - Generates multi-codec RD comparison chart & JSON/Markdown reports
"""

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_thesis import compute_bd_rate


ROOT_DIR = Path(__file__).resolve().parent
YUV_PATH = "/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv"
WIDTH = 1920
HEIGHT = 1080
FRAMES = 32
FFMPEG_BIN = "/usr/bin/ffmpeg"
OUT_DIR = ROOT_DIR / "experiments" / "traditional_baselines"
TMP_DIR = ROOT_DIR / "out_bin" / "traditional_baselines"


def read_yuv420_frames(path: str, width: int, height: int, num_frames: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    y_sz = width * height
    uv_sz = (width // 2) * (height // 2)
    frames = []
    with open(path, "rb") as f:
        for _ in range(num_frames):
            y = np.frombuffer(f.read(y_sz), dtype=np.uint8).reshape(height, width)
            u = np.frombuffer(f.read(uv_sz), dtype=np.uint8).reshape(height // 2, width // 2)
            v = np.frombuffer(f.read(uv_sz), dtype=np.uint8).reshape(height // 2, width // 2)
            frames.append((y, u, v))
    return frames


def plane_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def eval_ffmpeg_codec(
    gt_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    codec_name: str,
    ffmpeg_codec: str,
    preset: str,
    crfs: List[int],
    ext: str,
    extra_params_flag: str,
    extra_params_val: str,
) -> List[Dict[str, float]]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for crf in crfs:
        bitstream_path = TMP_DIR / f"{codec_name}_{preset}_crf{crf}.{ext}"
        recon_yuv_path = TMP_DIR / f"{codec_name}_{preset}_crf{crf}_recon.yuv"

        # Encode raw YUV420 -> raw elementary stream (.264 / .265)
        enc_cmd = [
            FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", "24",
            "-i", YUV_PATH,
            "-frames:v", str(FRAMES),
            "-c:v", ffmpeg_codec,
            "-preset", preset,
            "-tune", "zerolatency",
            "-crf", str(crf),
            "-g", "9999",
            "-bf", "0",
            extra_params_flag, extra_params_val,
            str(bitstream_path),
        ]
        t0 = time.perf_counter()
        subprocess.run(enc_cmd, check=True)
        enc_sec = time.perf_counter() - t0

        total_bytes = os.path.getsize(bitstream_path)
        bpp = (total_bytes * 8.0) / float(FRAMES * WIDTH * HEIGHT)

        # Decode elementary stream -> raw YUV420
        dec_cmd = [
            FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(bitstream_path),
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            str(recon_yuv_path),
        ]
        t0 = time.perf_counter()
        subprocess.run(dec_cmd, check=True)
        dec_sec = time.perf_counter() - t0

        rec_frames = read_yuv420_frames(str(recon_yuv_path), WIDTH, HEIGHT, FRAMES)
        py_list, pu_list, pv_list, p611_list = [], [], [], []
        for (gy, gu, gv), (ry, ru, rv) in zip(gt_frames, rec_frames):
            py = plane_psnr(gy, ry)
            pu = plane_psnr(gu, ru)
            pv = plane_psnr(gv, rv)
            p611 = (6.0 * py + pu + pv) / 8.0
            py_list.append(py)
            pu_list.append(pu)
            pv_list.append(pv)
            p611_list.append(p611)

        # Clean up large temporary recon yuv to save disk space
        if recon_yuv_path.exists():
            recon_yuv_path.unlink()

        row = {
            "codec": f"{codec_name}_{preset}",
            "crf": crf,
            "frames": FRAMES,
            "total_bytes": total_bytes,
            "bpp": bpp,
            "psnr_db": float(np.mean(p611_list)),
            "psnr_y_db": float(np.mean(py_list)),
            "psnr_u_db": float(np.mean(pu_list)),
            "psnr_v_db": float(np.mean(pv_list)),
            "encoder_fps": FRAMES / max(enc_sec, 1e-6),
            "decoder_fps": FRAMES / max(dec_sec, 1e-6),
            "bitstream_path": str(bitstream_path),
        }
        results.append(row)
        print(
            f"[{codec_name:4s} {preset:8s}][CRF={crf:2d}] bytes={total_bytes:7d} | "
            f"bpp={bpp:.5f} | YUV={row['psnr_db']:.2f} dB (Y={row['psnr_y_db']:.2f}) | "
            f"Enc={row['encoder_fps']:.1f} FPS | Dec={row['decoder_fps']:.1f} FPS"
        )
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_frames = read_yuv420_frames(YUV_PATH, WIDTH, HEIGHT, FRAMES)

    # Low-delay single I-frame (matches DCVC-RT intra-period=-1)
    # CRFs chosen from high to low so bpp goes low -> high (same order as QP 16->63)
    crfs_h264 = [37, 32, 27, 22]
    crfs_h265 = [37, 32, 27, 22]

    all_trad = {
        "h264_x264_medium": eval_ffmpeg_codec(
            gt_frames, "h264", "libx264", "medium", crfs_h264, "h264",
            "-x264-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0",
        ),
        "h264_x264_veryslow": eval_ffmpeg_codec(
            gt_frames, "h264", "libx264", "veryslow", crfs_h264, "h264",
            "-x264-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0",
        ),
        "h265_x265_medium": eval_ffmpeg_codec(
            gt_frames, "h265", "libx265", "medium", crfs_h265, "h265",
            "-x265-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0:log-level=error",
        ),
        "h265_x265_veryslow": eval_ffmpeg_codec(
            gt_frames, "h265", "libx265", "veryslow", crfs_h265, "h265",
            "-x265-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0:log-level=error",
        ),
    }

    # Load Neural Codecs (Official DCVC-RT, v.1, v.2)
    with open(ROOT_DIR / "experiments" / "Asymmetric_DCVC-RT_v.1" / "Asymmetric_DCVC-RT_v.1_benchmark_results.json") as f:
        v1_data = json.load(f)
    with open(ROOT_DIR / "experiments" / "Asymmetric_DCVC-RT_v.2" / "Asymmetric_DCVC-RT_v.2_benchmark_results.json") as f:
        v2_data = json.load(f)

    neural_models = {
        "Official_DCVC-RT": v2_data["official_dcvc_rt"],
        "Asymmetric_DCVC-RT_v.1": v1_data["asymmetric_dcvc_fp16_enc"],
        "Asymmetric_DCVC-RT_v.2": v2_data["asymmetric_dcvc_fp16_enc"],
    }

    # Compute BD-Rate / BD-PSNR against every traditional anchor (both YUV420 and PSNR-Y)
    bd_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for anchor_name, anchor_rows in all_trad.items():
        bd_summary[anchor_name] = {}
        r_a = [x["bpp"] for x in anchor_rows]
        p_a = [x["psnr_db"] for x in anchor_rows]
        py_a = [x["psnr_y_db"] for x in anchor_rows]
        for m_name, m_rows in neural_models.items():
            r_m = [x["bpp"] for x in m_rows]
            p_m = [x["psnr_db"] for x in m_rows]
            py_m = [x["psnr_y_db"] for x in m_rows]
            bdr_yuv, bdp_yuv = compute_bd_rate(r_a, p_a, r_m, p_m)
            bdr_y, bdp_y = compute_bd_rate(r_a, py_a, r_m, py_m)
            bd_summary[anchor_name][m_name] = {
                "yuv420_bd_rate_pct": bdr_yuv,
                "yuv420_bd_psnr_db": bdp_yuv,
                "psnr_y_bd_rate_pct": bdr_y,
                "psnr_y_bd_psnr_db": bdp_y,
            }

    out_json = OUT_DIR / "kimono_h264_h265_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "sequence": "Kimono_1920x1080_24.yuv",
                "frames": FRAMES,
                "setting": "Low-Delay Single-I (keyint=9999, bframes=0, zerolatency)",
                "traditional_codecs": all_trad,
                "bd_comparison_vs_traditional": bd_summary,
            },
            f,
            indent=2,
        )

    # Print summary table
    print("\n=== BD-Rate (%) Summary vs Traditional Codecs on Kimono 1080p (32f, Low-Delay) ===")
    print(f"{'Anchor':<20} | {'Model':<24} | {'YUV420 BD-Rate':>14} | {'YUV420 BD-PSNR':>14} | {'PSNR-Y BD-Rate':>14}")
    print("-" * 96)
    for anc, mdict in bd_summary.items():
        for mname, vals in mdict.items():
            b1 = f"{vals['yuv420_bd_rate_pct']:+.2f}%" if vals['yuv420_bd_rate_pct'] is not None else "N/A"
            p1 = f"{vals['yuv420_bd_psnr_db']:+.2f} dB" if vals['yuv420_bd_psnr_db'] is not None else "N/A"
            b2 = f"{vals['psnr_y_bd_rate_pct']:+.2f}%" if vals['psnr_y_bd_rate_pct'] is not None else "N/A"
            print(f"{anc:<20} | {mname:<24} | {b1:>14} | {p1:>14} | {b2:>14}")

    # Plot comprehensive multi-codec RD curve
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)
    curves = [
        ("H.264 (x264 medium)", all_trad["h264_x264_medium"], "x:", "#7f7f7f", 1.8),
        ("H.264 (x264 veryslow)", all_trad["h264_x264_veryslow"], "d:", "#8c564b", 1.9),
        ("H.265 (x265 medium)", all_trad["h265_x265_medium"], "v--", "#9467bd", 1.9),
        ("H.265 (x265 veryslow)", all_trad["h265_x265_veryslow"], "p--", "#d62728", 2.0),
        ("Official DCVC-RT (181.8G)", neural_models["Official_DCVC-RT"], "o-", "#1f77b4", 2.3),
        ("Asymmetric_DCVC-RT_v.1 (46.0G)", neural_models["Asymmetric_DCVC-RT_v.1"], "^-", "#ff7f0e", 2.2),
        ("Asymmetric_DCVC-RT_v.2 (46.0G)", neural_models["Asymmetric_DCVC-RT_v.2"], "s-", "#2ca02c", 2.3),
    ]
    for ax, key, title in (
        (axes[0], "psnr_db", "YUV420 (6:1:1) PSNR vs Bitrate"),
        (axes[1], "psnr_y_db", "Luminance (PSNR-Y) vs Bitrate"),
    ):
        for label, rows, fmt, color, lw in curves:
            ax.plot([r["bpp"] for r in rows], [r[key] for r in rows], fmt, color=color, lw=lw, ms=6.5, label=label)
        ax.set_xlabel("Bitrate (bpp)", fontsize=10.5)
        ax.set_ylabel("PSNR (dB)", fontsize=10.5)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlim(0.0, 0.14)
        ax.grid(True, ls="--", alpha=0.45)
        ax.legend(loc="lower right", fontsize=8.2)

    plt.suptitle("Kimono 1920x1080 (32 frames, Low-Delay): H.264 / H.265 vs DCVC-RT vs AsymmetricDCVC", fontsize=12.5)
    plt.tight_layout()
    chart_path = OUT_DIR / "kimono_all_codecs_rd_curve.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved Chart: {chart_path}")


if __name__ == "__main__":
    main()
