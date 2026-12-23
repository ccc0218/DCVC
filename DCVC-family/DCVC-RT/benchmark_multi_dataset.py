#!/usr/bin/env python3
"""Standard Multi-Dataset Generalization Benchmark (23 Sequences, 96 Frames, Low-Delay Single-I).

Evaluates across all 5 standard NVC benchmark datasets:
  - UVG (7x 1920x1080)
  - HEVC Class B (5x 1920x1080)
  - HEVC Class C (4x 832x480)
  - HEVC Class D (4x 416x240)
  - HEVC Class E (3x 1280x720)

Codecs compared under identical 96-frame Low-Delay Single-I YUV420 protocol:
  1. H.264 (x264 medium, zerolatency, keyint=9999, bframes=0)
  2. H.265 (x265 medium, zerolatency, keyint=9999, bframes=0)
  3. Official DCVC-RT (FP32, real .bin rANS)
  4. Asymmetric_DCVC-RT_v.2.1 (Semi-Asymmetric upper-bound, FP16 Edge -> FP32 Cloud, real .bin rANS)
  5. Asymmetric_DCVC-RT_v.3.2 (True Closed-Loop <21 TOPS, FP16 Edge -> FP32 Cloud, real .bin rANS)

Outputs -> experiments/multi_dataset_eval/:
  - multi_dataset_benchmark_results.json
  - multi_dataset_benchmark_report.md
  - multi_dataset_rd_curves.png
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "src" / "cpp"
if _CPP_DIR.is_dir() and str(_CPP_DIR) not in sys.path:
    sys.path.insert(0, str(_CPP_DIR))

from benchmark_thesis import (
    eval_asymmetric_qp,
    eval_official_dcvc_rt_qp,
    load_yuv420_sequence,
)
from benchmark_traditional_codecs import compute_bd_rate
from src.models.asymmetric_dcvc import AsymmetricDCVC, set_customized_cuda_inference
from src.models.image_model import DMCI
from src.models.video_model import DMC
from src.utils.common import get_state_dict
from src.utils.metrics import calc_psnr
from src.utils.video_reader import YUV420Reader


FRAMES = 96
RESET_INTERVAL = 32
QPS = [16, 32, 48, 63]
CRFS_H264 = [44, 38, 33, 28, 23, 18]
CRFS_H265 = [44, 38, 33, 28, 23, 18]


def _fmt_pct(val: Optional[float], width: int = 6) -> str:
    if val is None:
        return f"{'N/A':>{width+1}}"
    return f"{val:+{width}.2f}%"

OUT_DIR = _REPO_ROOT / "experiments" / "multi_dataset_eval"
BIN_ROOT = _REPO_ROOT / "out_bin" / "multi_dataset_eval"

DATASETS: Dict[str, List[Tuple[str, str, int, int, int]]] = {
    "UVG": [
        ("Beauty", "/workspace/G/Test_Sequence_UVG_YUV/UVG_Beauty_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("Bosphorus", "/workspace/G/Test_Sequence_UVG_YUV/UVG_Bosphorus_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("HoneyBee", "/workspace/G/Test_Sequence_UVG_YUV/UVG_HoneyBee_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("Jockey", "/workspace/G/Test_Sequence_UVG_YUV/UVG_Jockey_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("ReadySteadyGo", "/workspace/G/Test_Sequence_UVG_YUV/UVG_ReadySteadyGo_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("ShakeNDry", "/workspace/G/Test_Sequence_UVG_YUV/UVG_ShakeNDry_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
        ("YachtRide", "/workspace/G/Test_Sequence_UVG_YUV/UVG_YachtRide_1920x1080_120fps_420_8bit.yuv", 1920, 1080, 120),
    ],
    "HEVC_ClassB": [
        ("BQTerrace", "/workspace/G/Jem_Test_Sequence/ClassB/BQTerrace_1920x1080_60.yuv", 1920, 1080, 60),
        ("BasketballDrive", "/workspace/G/Jem_Test_Sequence/ClassB/BasketballDrive_1920x1080_50.yuv", 1920, 1080, 50),
        ("Cactus", "/workspace/G/Jem_Test_Sequence/ClassB/Cactus_1920x1080_50.yuv", 1920, 1080, 50),
        ("Kimono", "/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv", 1920, 1080, 24),
        ("ParkScene", "/workspace/G/Jem_Test_Sequence/ClassB/ParkScene_1920x1080_24.yuv", 1920, 1080, 24),
    ],
    "HEVC_ClassC": [
        ("BQMall", "/workspace/G/Jem_Test_Sequence/ClassC/BQMall_832x480_60.yuv", 832, 480, 60),
        ("BasketballDrill", "/workspace/G/Jem_Test_Sequence/ClassC/BasketballDrill_832x480_50.yuv", 832, 480, 50),
        ("PartyScene", "/workspace/G/Jem_Test_Sequence/ClassC/PartyScene_832x480_50.yuv", 832, 480, 50),
        ("RaceHorsesC", "/workspace/G/Jem_Test_Sequence/ClassC/RaceHorses_832x480_30.yuv", 832, 480, 30),
    ],
    "HEVC_ClassD": [
        ("BQSquare", "/workspace/G/Jem_Test_Sequence/ClassD/BQSquare_416x240_60.yuv", 416, 240, 60),
        ("BasketballPass", "/workspace/G/Jem_Test_Sequence/ClassD/BasketballPass_416x240_50.yuv", 416, 240, 50),
        ("BlowingBubbles", "/workspace/G/Jem_Test_Sequence/ClassD/BlowingBubbles_416x240_50.yuv", 416, 240, 50),
        ("RaceHorsesD", "/workspace/G/Jem_Test_Sequence/ClassD/RaceHorses_416x240_30.yuv", 416, 240, 30),
    ],
    "HEVC_ClassE": [
        ("FourPeople", "/workspace/G/Jem_Test_Sequence/ClassE/FourPeople_1280x720_60.yuv", 1280, 720, 60),
        ("Johnny", "/workspace/G/Jem_Test_Sequence/ClassE/Johnny_1280x720_60.yuv", 1280, 720, 60),
        ("KristenAndSara", "/workspace/G/Jem_Test_Sequence/ClassE/KristenAndSara_1280x720_60.yuv", 1280, 720, 60),
    ],
}


def load_raw_yuv_frames(yuv_path: str, width: int, height: int, n_frames: int):
    reader = YUV420Reader(yuv_path, width, height)
    gt = []
    for _ in range(n_frames):
        y, uv = reader.read_one_frame()
        if y is None:
            break
        gt.append((y.astype(np.float64), uv[0:1].astype(np.float64), uv[1:2].astype(np.float64)))
    reader.close()
    return gt


def eval_ffmpeg_seq(
    yuv_path: str,
    gt_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    width: int,
    height: int,
    fps: int,
    encoder: str,
    preset: str,
    crfs: List[int],
    ext: str,
    extra_flag: str,
    extra_val: str,
) -> List[Dict[str, float]]:
    n_frames = len(gt_frames)
    results = []
    with tempfile.TemporaryDirectory(prefix="eval_trad_") as tmpdir:
        for crf in crfs:
            bit_path = os.path.join(tmpdir, f"out_crf{crf}.{ext}")
            rec_yuv = os.path.join(tmpdir, f"rec_crf{crf}.yuv")

            enc_cmd = [
                "/usr/bin/ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
                "-r", str(fps), "-i", yuv_path,
                "-frames:v", str(n_frames),
                "-c:v", encoder, "-preset", preset, "-tune", "zerolatency",
                "-crf", str(crf),
                extra_flag, extra_val,
                bit_path,
            ]
            t0 = time.perf_counter()
            subprocess.run(enc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            enc_sec = time.perf_counter() - t0
            total_bytes = os.path.getsize(bit_path)

            dec_cmd = [
                "/usr/bin/ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-r", str(fps), "-i", bit_path,
                "-vsync", "0",
                "-f", "rawvideo", "-pix_fmt", "yuv420p",
                rec_yuv,
            ]
            t1 = time.perf_counter()
            subprocess.run(dec_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            dec_sec = time.perf_counter() - t1

            rec_frames = load_raw_yuv_frames(rec_yuv, width, height, n_frames)
            assert len(rec_frames) == n_frames, f"Decoded {len(rec_frames)} != {n_frames} for {yuv_path}"

            py_l, pu_l, pv_l, pall_l = [], [], [], []
            for (gy, gu, gv), (ry, ru, rv) in zip(gt_frames, rec_frames):
                py = calc_psnr(gy, ry)
                pu = calc_psnr(gu, ru)
                pv = calc_psnr(gv, rv)
                py_l.append(py)
                pu_l.append(pu)
                pv_l.append(pv)
                pall_l.append((6.0 * py + pu + pv) / 8.0)

            bpp = (total_bytes * 8.0) / float(n_frames * width * height)
            results.append({
                "crf": crf,
                "frames": n_frames,
                "total_bytes": total_bytes,
                "bpp": bpp,
                "psnr_db": float(np.mean(pall_l)),
                "psnr_y_db": float(np.mean(py_l)),
                "psnr_u_db": float(np.mean(pu_l)),
                "psnr_v_db": float(np.mean(pv_l)),
                "encoder_fps": n_frames / max(enc_sec, 1e-6),
                "decoder_fps": n_frames / max(dec_sec, 1e-6),
            })
    return results


def load_asymmetric_model(ckpt_path: str, dmc_sd: Dict[str, torch.Tensor], device: torch.device) -> AsymmetricDCVC:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    sd = ckpt["student"] if (isinstance(ckpt, dict) and "student" in ckpt) else ckpt
    arch = sd.get("arch_config", {}) if isinstance(sd, dict) else {}
    model = AsymmetricDCVC(
        channel_scale=arch.get("channel_scale", cfg.get("channel_scale", 0.5)),
        y_mid_channels=arch.get("y_mid_channels", cfg.get("y_mid_channels", None)),
        refine_channels=arch.get("refine_channels", cfg.get("refine_channels", 32)),
        refine_blocks=arch.get("refine_blocks", cfg.get("refine_blocks", 4)),
        refine_mode=arch.get("refine_mode", cfg.get("refine_mode", "pixel")),
        unfreeze_cloud=False,
        light_dpb=arch.get("light_dpb", cfg.get("light_dpb", False)),
        light_updater_blocks=arch.get("light_updater_blocks", cfg.get("light_updater_blocks", 1)),
        fe_part1_blocks=arch.get("fe_part1_blocks", cfg.get("fe_part1_blocks", 2)),
        fe_part2_blocks=arch.get("fe_part2_blocks", cfg.get("fe_part2_blocks", 4)),
        pretrained_edge_enc=arch.get("pretrained_edge_enc", cfg.get("pretrained_edge_enc", False)),
        gated_light_dpb=arch.get("gated_light_dpb", cfg.get("gated_light_dpb", False)),
        dilated_edge_fe=arch.get("dilated_edge_fe", cfg.get("dilated_edge_fe", False)),
        ctx_fusion=arch.get("ctx_fusion", cfg.get("ctx_fusion", False)),
        qat_int8=arch.get("qat_int8", cfg.get("qat_int8", False)),
        det_entropy_grid=arch.get("det_entropy_grid", cfg.get("det_entropy_grid", False)),
        sem_single_scale=arch.get("sem_single_scale", cfg.get("sem_single_scale", False)),
        pretrained_edge_loop=arch.get("pretrained_edge_loop", cfg.get("pretrained_edge_loop", False)),
    )
    model.load_pretrained_dmc(dmc_sd, warm_start_qp=True)
    model.load_student_state_dict(sd)
    return model.to(device).eval()


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BIN_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for multi-dataset neural evaluation!"
    gpu_name = torch.cuda.get_device_name(device)
    print("=" * 88)
    print(f"[Multi-Dataset Eval] GPU: {gpu_name} | Frames: {FRAMES} | ResetInterval: {RESET_INTERVAL} | QPs: {QPS}")
    print("=" * 88, flush=True)

    set_customized_cuda_inference(False)
    dmc_sd = get_state_dict(str(_REPO_ROOT / "checkpoints" / "cvpr2025_video.pth.tar"))
    dmci_sd = get_state_dict(str(_REPO_ROOT / "checkpoints" / "cvpr2025_image.pth.tar"))

    i_net = DMCI()
    i_net.load_state_dict(dmci_sd, strict=True)
    i_net = i_net.to(device).eval()

    orig_dmc = DMC()
    orig_dmc.load_state_dict(dmc_sd, strict=True)
    orig_dmc = orig_dmc.to(device).eval()

    asym_models: Dict[str, AsymmetricDCVC] = {
        "Asymmetric_DCVC-RT_v.2.1": load_asymmetric_model(
            str(_REPO_ROOT / "checkpoints/Asymmetric_DCVC-RT_v.2.1/Asymmetric_DCVC-RT_v.2.1_stage2_best.pth"),
            dmc_sd,
            device,
        ),
        "Asymmetric_DCVC-RT_v.3.2": load_asymmetric_model(
            str(_REPO_ROOT / "checkpoints/Asymmetric_DCVC-RT_v.3.2/Asymmetric_DCVC-RT_v.3.2_stage3_best.pth"),
            dmc_sd,
            device,
        ),
    }

    all_results: Dict[str, Dict[str, Dict[str, List[Dict[str, float]]]]] = {}

    for ds_name, seq_list in DATASETS.items():
        all_results[ds_name] = {}
        print(f"\n>>> Dataset: {ds_name} ({len(seq_list)} sequences)", flush=True)
        for seq_name, yuv_path, width, height, fps in seq_list:
            t_seq = time.perf_counter()
            assert os.path.isfile(yuv_path), f"Missing YUV: {yuv_path}"
            gt_raw = load_raw_yuv_frames(yuv_path, width, height, FRAMES)
            frames_t, raw_refs = load_yuv420_sequence(yuv_path, width, height, FRAMES, device)
            n_f = len(frames_t)

            seq_res: Dict[str, List[Dict[str, float]]] = {}

            # 1. H.264 (x264 medium) & H.265 (x265 medium)
            seq_res["H.264_x264_medium"] = eval_ffmpeg_seq(
                yuv_path, gt_raw, width, height, fps, "libx264", "medium", CRFS_H264, "h264",
                "-x264-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0",
            )
            seq_res["H.265_x265_medium"] = eval_ffmpeg_seq(
                yuv_path, gt_raw, width, height, fps, "libx265", "medium", CRFS_H265, "h265",
                "-x265-params", "keyint=9999:min-keyint=9999:scenecut=0:bframes=0:log-level=error",
            )

            # 2. Official DCVC-RT
            off_rows = []
            for qp in QPS:
                bin_p = str(BIN_ROOT / ds_name / f"official_{seq_name}_q{qp}.bin")
                r, _ = eval_official_dcvc_rt_qp(
                    p_net=orig_dmc,
                    i_net=i_net,
                    frames_t=frames_t,
                    raw_refs=raw_refs,
                    width=width,
                    height=height,
                    qp=qp,
                    reset_interval=RESET_INTERVAL,
                    force_zero_thres=0.12,
                    bin_path=bin_p,
                    use_half=False,
                    capture_frame_idx=-1,
                )
                off_rows.append(r)
            seq_res["Official_DCVC-RT"] = off_rows

            # 3. Asymmetric models (v.2.1 & v.3.2)
            for m_name, model in asym_models.items():
                m_rows = []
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
                    m_rows.append(r)
                seq_res[m_name] = m_rows

            all_results[ds_name][seq_name] = seq_res

            # Quick inline print of v.3.2 vs x265_medium & x264_medium
            r_x265 = [x["bpp"] for x in seq_res["H.265_x265_medium"]]
            p_x265 = [x["psnr_db"] for x in seq_res["H.265_x265_medium"]]
            r_x264 = [x["bpp"] for x in seq_res["H.264_x264_medium"]]
            p_x264 = [x["psnr_db"] for x in seq_res["H.264_x264_medium"]]
            r_off = [x["bpp"] for x in seq_res["Official_DCVC-RT"]]
            p_off = [x["psnr_db"] for x in seq_res["Official_DCVC-RT"]]
            r_32 = [x["bpp"] for x in seq_res["Asymmetric_DCVC-RT_v.3.2"]]
            p_32 = [x["psnr_db"] for x in seq_res["Asymmetric_DCVC-RT_v.3.2"]]
            bdr_x264, _ = compute_bd_rate(r_x264, p_x264, r_32, p_32)
            bdr_x265, _ = compute_bd_rate(r_x265, p_x265, r_32, p_32)
            bdr_off, _ = compute_bd_rate(r_off, p_off, r_32, p_32)
            max_d = max(x.get("max_y_hat_abs_diff", 0.0) for x in seq_res["Asymmetric_DCVC-RT_v.3.2"])
            efps = float(np.mean([x["encoder_fps"] for x in seq_res["Asymmetric_DCVC-RT_v.3.2"]]))
            dfps = float(np.mean([x["decoder_fps"] for x in seq_res["Asymmetric_DCVC-RT_v.3.2"]]))
            print(
                f"  [{ds_name:11s} | {seq_name:15s} {width:4d}x{height:<4d} {n_f}f] "
                f"v.3.2 vs x264: {_fmt_pct(bdr_x264)} | vs x265: {_fmt_pct(bdr_x265)} | "
                f"vs DCVC-RT: {_fmt_pct(bdr_off)} | Enc={efps:5.1f} Dec={dfps:5.1f} FPS | "
                f"max|dy|={max_d:.1e} ({time.perf_counter()-t_seq:.1f}s)",
                flush=True,
            )

            # Incremental checkpoint save after each sequence
            with open(OUT_DIR / "multi_dataset_partial.json", "w", encoding="utf-8") as fp_part:
                json.dump(all_results, fp_part)

            # Remove temp .bin files per sequence to save disk space
            for f in (BIN_ROOT / ds_name).glob(f"*_{seq_name}_q*.bin"):
                try:
                    f.unlink()
                except OSError:
                    pass
            del frames_t, raw_refs
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Aggregate Per-Sequence, Per-Dataset & Overall BD-Rate Statistics
    # ------------------------------------------------------------------
    anchors = ["H.264_x264_medium", "H.265_x265_medium", "Official_DCVC-RT"]
    eval_models = ["Official_DCVC-RT", "Asymmetric_DCVC-RT_v.2.1", "Asymmetric_DCVC-RT_v.3.2"]

    per_seq_bd: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]]] = {}
    dataset_summary: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = {}
    dataset_fps: Dict[str, Dict[str, Dict[str, float]]] = {}

    for ds_name, seq_map in all_results.items():
        per_seq_bd[ds_name] = {}
        dataset_summary[ds_name] = {anc: {} for anc in anchors}
        dataset_fps[ds_name] = {}

        for m_name in eval_models:
            efps_all, dfps_all, maxd_all = [], [], []
            for seq_name, sres in seq_map.items():
                efps_all.extend(x["encoder_fps"] for x in sres[m_name])
                dfps_all.extend(x["decoder_fps"] for x in sres[m_name])
                maxd_all.extend(x.get("max_y_hat_abs_diff", 0.0) for x in sres[m_name])
            dataset_fps[ds_name][m_name] = {
                "enc_fps": float(np.mean(efps_all)),
                "dec_fps": float(np.mean(dfps_all)),
                "max_y_hat_diff": float(max(maxd_all)) if maxd_all else 0.0,
            }

        for seq_name, sres in seq_map.items():
            per_seq_bd[ds_name][seq_name] = {}
            for anc in anchors:
                per_seq_bd[ds_name][seq_name][anc] = {}
                ra = [x["bpp"] for x in sres[anc]]
                pa = [x["psnr_db"] for x in sres[anc]]
                pya = [x["psnr_y_db"] for x in sres[anc]]
                for m_name in eval_models:
                    rm = [x["bpp"] for x in sres[m_name]]
                    pm = [x["psnr_db"] for x in sres[m_name]]
                    pym = [x["psnr_y_db"] for x in sres[m_name]]
                    if m_name == anc:
                        bdr_yuv, bdp_yuv, bdr_y, bdp_y = 0.0, 0.0, 0.0, 0.0
                    else:
                        bdr_yuv, bdp_yuv = compute_bd_rate(ra, pa, rm, pm)
                        bdr_y, bdp_y = compute_bd_rate(ra, pya, rm, pym)
                    per_seq_bd[ds_name][seq_name][anc][m_name] = {
                        "yuv420_bd_rate": bdr_yuv,
                        "yuv420_bd_psnr": bdp_yuv,
                        "psnr_y_bd_rate": bdr_y,
                        "psnr_y_bd_psnr": bdp_y,
                    }

        # Average BD-Rate across sequences in dataset (standard NVC reporting convention)
        for anc in anchors:
            for m_name in eval_models:
                vals_r = [
                    per_seq_bd[ds_name][s][anc][m_name]["yuv420_bd_rate"]
                    for s in seq_map
                    if per_seq_bd[ds_name][s][anc][m_name]["yuv420_bd_rate"] is not None
                ]
                vals_p = [
                    per_seq_bd[ds_name][s][anc][m_name]["yuv420_bd_psnr"]
                    for s in seq_map
                    if per_seq_bd[ds_name][s][anc][m_name]["yuv420_bd_psnr"] is not None
                ]
                vals_ry = [
                    per_seq_bd[ds_name][s][anc][m_name]["psnr_y_bd_rate"]
                    for s in seq_map
                    if per_seq_bd[ds_name][s][anc][m_name]["psnr_y_bd_rate"] is not None
                ]
                vals_py = [
                    per_seq_bd[ds_name][s][anc][m_name]["psnr_y_bd_psnr"]
                    for s in seq_map
                    if per_seq_bd[ds_name][s][anc][m_name]["psnr_y_bd_psnr"] is not None
                ]
                dataset_summary[ds_name][anc][m_name] = {
                    "yuv420_bd_rate": float(np.mean(vals_r)) if vals_r else None,
                    "yuv420_bd_psnr": float(np.mean(vals_p)) if vals_p else None,
                    "psnr_y_bd_rate": float(np.mean(vals_ry)) if vals_ry else None,
                    "psnr_y_bd_psnr": float(np.mean(vals_py)) if vals_py else None,
                }

    # Overall average across all 5 datasets (equal weight per dataset, matching DCVC-RT Table 2)
    overall_summary: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {anc: {} for anc in anchors}
    for anc in anchors:
        for m_name in eval_models:
            ds_names = list(DATASETS.keys())
            vr = [dataset_summary[d][anc][m_name]["yuv420_bd_rate"] for d in ds_names if dataset_summary[d][anc][m_name]["yuv420_bd_rate"] is not None]
            vp = [dataset_summary[d][anc][m_name]["yuv420_bd_psnr"] for d in ds_names if dataset_summary[d][anc][m_name]["yuv420_bd_psnr"] is not None]
            vry = [dataset_summary[d][anc][m_name]["psnr_y_bd_rate"] for d in ds_names if dataset_summary[d][anc][m_name]["psnr_y_bd_rate"] is not None]
            vpy = [dataset_summary[d][anc][m_name]["psnr_y_bd_psnr"] for d in ds_names if dataset_summary[d][anc][m_name]["psnr_y_bd_psnr"] is not None]
            overall_summary[anc][m_name] = {
                "yuv420_bd_rate": float(np.mean(vr)) if vr else None,
                "yuv420_bd_psnr": float(np.mean(vp)) if vp else None,
                "psnr_y_bd_rate": float(np.mean(vry)) if vry else None,
                "psnr_y_bd_psnr": float(np.mean(vpy)) if vpy else None,
            }

    payload = {
        "gpu_name": gpu_name,
        "frames": FRAMES,
        "reset_interval": RESET_INTERVAL,
        "setting": "Low-Delay Single-I (intra_period=-1, 96 frames, YUV420 6:1:1 PSNR, real .bin rANS)",
        "elapsed_sec": time.perf_counter() - t_all,
        "dataset_summary": dataset_summary,
        "overall_5dataset_avg": overall_summary,
        "dataset_fps": dataset_fps,
        "per_sequence_bd": per_seq_bd,
        "raw_results": all_results,
    }
    json_path = OUT_DIR / "multi_dataset_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------
    # Generate Markdown Report
    # ------------------------------------------------------------------
    md_lines: List[str] = []
    md_lines.append("# 多序列標準測試集泛化評測報告（5 大資料集 / 23 支序列 / 96 幀）")
    md_lines.append("")
    md_lines.append(f"- **測試硬體**：{gpu_name}（`FP16 Edge -> FP32 Entropy/Cloud`, 真實 `.bin` rANS 位元流）")
    md_lines.append(f"- **統一協定**：Low-Delay Single-I（`intra_period=-1`, `reset_interval={RESET_INTERVAL}`, 前 `{FRAMES}` 幀, 4 檔 QP `[16, 32, 48, 63]` / CRF `[37, 32, 27, 22]`, YUV420 `6:1:1` PSNR）")
    md_lines.append(f"- **總耗時**：`{(time.perf_counter() - t_all) / 60.0:.1f} min`")
    md_lines.append("")
    md_lines.append("## 1. 五大標準測試集綜合 BD-Rate 對照（YUV420，負值代表勝出省碼率）")
    md_lines.append("")
    for anc, anc_title in [
        ("H.265_x265_medium", "對照基準：H.265 (`x265 medium`, Low-Delay)"),
        ("H.264_x264_medium", "對照基準：H.264 (`x264 medium`, Low-Delay)"),
        ("Official_DCVC-RT", "對照基準：Official DCVC-RT (`252.3G` 閉環)"),
    ]:
        md_lines.append(f"### {anc_title}")
        md_lines.append("")
        md_lines.append("| 模型 | UVG (1080p×7) | HEVC-B (1080p×5) | HEVC-C (480p×4) | HEVC-D (240p×4) | HEVC-E (720p×3) | **5 集平均 (YUV420)** | **5 集平均 (PSNR-Y)** |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m_name in eval_models:
            cells = []
            for d in DATASETS:
                v = dataset_summary[d][anc][m_name]["yuv420_bd_rate"]
                cells.append(f"{v:+.2f}%" if v is not None else "N/A")
            ov = overall_summary[anc][m_name]["yuv420_bd_rate"]
            ovy = overall_summary[anc][m_name]["psnr_y_bd_rate"]
            ov_s = f"**{ov:+.2f}%**" if ov is not None else "N/A"
            ovy_s = f"**{ovy:+.2f}%**" if ovy is not None else "N/A"
            md_lines.append(f"| {m_name} | " + " | ".join(cells) + f" | {ov_s} | {ovy_s} |")
        md_lines.append("")

    md_lines.append("## 2. 各資料集實測速度（RTX 5090）與跨精度位元流零誤差驗證")
    md_lines.append("")
    md_lines.append("| 資料集 (解析度) | Official Enc / Dec FPS | `v.2.1` Enc / Dec FPS | **`v.3.2` (<21 TOPS) Enc / Dec FPS** | `v.3.2` 編碼加速比 | `v.3.2` `max\\|Δy_hat\\|` |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    res_map = {"UVG": "1920×1080", "HEVC_ClassB": "1920×1080", "HEVC_ClassC": "832×480", "HEVC_ClassD": "416×240", "HEVC_ClassE": "1280×720"}
    for d in DATASETS:
        o = dataset_fps[d]["Official_DCVC-RT"]
        v21 = dataset_fps[d]["Asymmetric_DCVC-RT_v.2.1"]
        v32 = dataset_fps[d]["Asymmetric_DCVC-RT_v.3.2"]
        spd = v32["enc_fps"] / max(o["enc_fps"], 1e-6)
        md_lines.append(
            f"| {d} ({res_map[d]}) | {o['enc_fps']:.1f} / {o['dec_fps']:.1f} | "
            f"{v21['enc_fps']:.1f} / {v21['dec_fps']:.1f} | **{v32['enc_fps']:.1f} / {v32['dec_fps']:.1f}** | "
            f"**{spd:.2f}×** | `{v32['max_y_hat_diff']:.1e}` |"
        )
    md_lines.append("")

    md_lines.append("## 3. 23 支序列逐片明細（`Asymmetric_DCVC-RT_v.3.2` 96 幀 YUV420 BD-Rate）")
    md_lines.append("")
    md_lines.append("| 資料集 | 序列 | 解析度 | `v.3.2` vs H.264 (`x264 med`) | `v.3.2` vs H.265 (`x265 med`) | `v.3.2` vs DCVC-RT | `v.2.1` vs H.265 (`x265 med`) | `v.3.2` Enc FPS |")
    md_lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for d, seq_list in DATASETS.items():
        for seq_name, _, w, h, _ in seq_list:
            b264 = per_seq_bd[d][seq_name]["H.264_x264_medium"]["Asymmetric_DCVC-RT_v.3.2"]["yuv420_bd_rate"]
            b265 = per_seq_bd[d][seq_name]["H.265_x265_medium"]["Asymmetric_DCVC-RT_v.3.2"]["yuv420_bd_rate"]
            boff = per_seq_bd[d][seq_name]["Official_DCVC-RT"]["Asymmetric_DCVC-RT_v.3.2"]["yuv420_bd_rate"]
            b265_21 = per_seq_bd[d][seq_name]["H.265_x265_medium"]["Asymmetric_DCVC-RT_v.2.1"]["yuv420_bd_rate"]
            efps = float(np.mean([x["encoder_fps"] for x in all_results[d][seq_name]["Asymmetric_DCVC-RT_v.3.2"]]))
            md_lines.append(
                f"| {d} | {seq_name} | {w}×{h} | "
                f"{_fmt_pct(b264, 0)} | {_fmt_pct(b265, 0)} | {_fmt_pct(boff, 0)} | {_fmt_pct(b265_21, 0)} | {efps:.1f} |"
            )

    md_path = OUT_DIR / "multi_dataset_benchmark_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # ------------------------------------------------------------------
    # Plot 2x3 Multi-Dataset RD Curves + Bar Chart vs H.265
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=180)
    ds_order = ["UVG", "HEVC_ClassB", "HEVC_ClassC", "HEVC_ClassD", "HEVC_ClassE"]
    curve_specs = [
        ("H.264_x264_medium", "H.264 (x264 med)", "x:", "#7f7f7f", 1.8),
        ("H.265_x265_medium", "H.265 (x265 med)", "v--", "#9467bd", 2.0),
        ("Official_DCVC-RT", "Official DCVC-RT (252G)", "o-", "#1f77b4", 2.2),
        ("Asymmetric_DCVC-RT_v.2.1", "v.2.1 (Semi-Asym)", "s-", "#2ca02c", 2.1),
        ("Asymmetric_DCVC-RT_v.3.2", "v.3.2 (<21 TOPS True CL)", "P-", "#d62728", 2.5),
    ]
    for idx, ds_name in enumerate(ds_order):
        ax = axes[idx // 3][idx % 3]
        seq_map = all_results[ds_name]
        for key, label, fmt, color, lw in curve_specs:
            n_pts = len(next(iter(seq_map.values()))[key])
            avg_bpp = [float(np.mean([seq_map[s][key][q]["bpp"] for s in seq_map])) for q in range(n_pts)]
            avg_psnr = [float(np.mean([seq_map[s][key][q]["psnr_db"] for s in seq_map])) for q in range(n_pts)]
            ax.plot(avg_bpp, avg_psnr, fmt, color=color, lw=lw, ms=6.0, label=label)
        b265_32 = dataset_summary[ds_name]["H.265_x265_medium"]["Asymmetric_DCVC-RT_v.3.2"]["yuv420_bd_rate"]
        b265_lbl = f"{b265_32:+.1f}%" if b265_32 is not None else "N/A"
        ax.set_title(f"{ds_name} ({res_map[ds_name]}, {len(seq_map)} seqs)\nv.3.2 vs x265: {b265_lbl}", fontsize=10.5)
        ax.set_xlabel("Average Bitrate (bpp)", fontsize=9.5)
        ax.set_ylabel("Average YUV420 PSNR (dB)", fontsize=9.5)
        ax.grid(True, ls="--", alpha=0.45)
        ax.legend(loc="lower right", fontsize=7.6)

    # Subplot (1, 2): Grouped BD-Rate Bar Chart vs H.265 (x265 medium)
    ax_bar = axes[1][2]
    x_pos = np.arange(len(ds_order) + 1)
    labels_bar = ["UVG", "ClassB", "ClassC", "ClassD", "ClassE", "5-DS Avg"]
    w_bar = 0.26
    for j, (m_key, m_lbl, col) in enumerate([
        ("Official_DCVC-RT", "Official DCVC-RT", "#1f77b4"),
        ("Asymmetric_DCVC-RT_v.2.1", "v.2.1 (Semi-Asym)", "#2ca02c"),
        ("Asymmetric_DCVC-RT_v.3.2", "v.3.2 (<21 TOPS CL)", "#d62728"),
    ]):
        vals = [dataset_summary[d]["H.265_x265_medium"][m_key]["yuv420_bd_rate"] for d in ds_order]
        vals.append(overall_summary["H.265_x265_medium"][m_key]["yuv420_bd_rate"])
        bars = ax_bar.bar(x_pos + (j - 1) * w_bar, vals, width=w_bar, color=col, label=m_lbl, alpha=0.9)
        if m_key == "Asymmetric_DCVC-RT_v.3.2":
            for b, v in zip(bars, vals):
                ax_bar.text(b.get_x() + b.get_width() / 2, v - 3.5 if v < 0 else v + 1.5, f"{v:+.0f}%", ha="center", va="top" if v < 0 else "bottom", fontsize=7.5, fontweight="bold", color="#b00000")
    ax_bar.axhline(0.0, color="#222222", lw=1.0)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels_bar, fontsize=8.8)
    ax_bar.set_ylabel("YUV420 BD-Rate vs H.265 x265 med (%)", fontsize=9.5)
    ax_bar.set_title("BD-Rate Savings vs H.265 (Lower / Negative = Better)", fontsize=10.5)
    ax_bar.grid(True, axis="y", ls="--", alpha=0.45)
    ax_bar.legend(loc="lower left", fontsize=7.6)

    plt.suptitle("Multi-Dataset Generalization Benchmark (23 Sequences, 96 Frames, Low-Delay Single-I)", fontsize=13)
    plt.tight_layout()
    plot_path = OUT_DIR / "multi_dataset_rd_curves.png"
    plt.savefig(plot_path)
    plt.close()

    print("\n" + "=" * 88)
    print(f"[DONE] Saved JSON  : {json_path}")
    print(f"[DONE] Saved Report: {md_path}")
    print(f"[DONE] Saved Chart : {plot_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
