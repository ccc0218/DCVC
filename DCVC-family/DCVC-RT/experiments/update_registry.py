#!/usr/bin/env python3
"""Master experiment registry generator for Asymmetric_DCVC-RT versions.

Reads all archived `experiments/Asymmetric_DCVC-RT_v.*/` JSON reports and
writes a clean, styled Excel workbook:
    `experiments/Asymmetric_DCVC-RT_Registry.xlsx`

Usage:
    python experiments/update_registry.py
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT_DIR / "experiments"
OUT_XLSX = EXP_DIR / "Asymmetric_DCVC-RT_Registry.xlsx"


# Static metadata for each version (metrics are auto-loaded from JSON if present)
VERSION_CATALOG: List[Dict[str, Any]] = [
    {
        "version": "Official_DCVC-RT (Baseline)",
        "date": "2025-CVPR (Pretrained)",
        "status": "Baseline",
        "base_model": "Microsoft DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "Original FeatureExtractor(256) + ContextualEncoder(256->128), std 3x3 Conv",
        "cloud_arch": "Original Decoder(256) + ReconGeneration(320) + 2x SpatialPrior Entropy",
        "freeze_policy": "Official Pretrained (No Finetuning)",
        "loss_and_train": "Official MSRA multi-stage training",
        "dataset_epochs": "Official Pretrained",
        "train_hours": "-",
        "ckpt_path": "checkpoints/cvpr2025_video.pth.tar",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.1/",
        "git_ref": "upstream/main",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.1" / "Asymmetric_DCVC-RT_v.1_benchmark_results.json",
        "json_key": "official_dcvc_rt",
        "is_baseline": True,
        "notes": "1080p@30fps 需 10.91 TFLOPS (~35-45 TOPS 實務)，超出 Xavier NX 21 TOPS 上限",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.1",
        "date": "2026-12-08",
        "status": "Completed",
        "base_model": "DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "0.5x 通道剪枝 (256->128, 128->64) + 3x3 全改 DepthwiseSeparableConv2d + 1x1 out_proj (64->128)",
        "cloud_arch": "100% 凍結官方 CloudDecoder & 熵模型 + 1080p 像素域 RefinementNet (4x NAFBlock, 32ch, 0.035M)",
        "freeze_policy": "CloudDecoder + EntropyModel 100% Frozen (304 tensors); 僅訓 EdgeEncoder + RefinementNet",
        "loss_and_train": "Stage1: Latent KD MSE+0.1*MSE_x; Stage2: R+λD (等權重 YCbCr 1:1:1 MSE, seq_len=3, BF16+FP32熵)",
        "dataset_epochs": "Vimeo-90K (64,612 clips, 256x256, seq=3) | S1:10 Ep + S2:20 Ep",
        "train_hours": 9.32,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.1/Asymmetric_DCVC-RT_v.1_stage2_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.1/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.1",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.1" / "Asymmetric_DCVC-RT_v.1_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.1" / "Asymmetric_DCVC-RT_v.1_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.1" / "Asymmetric_DCVC-RT_v.1_train_log_stage2.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "Edge MACs -74.71% 符合 Xavier 21 TOPS; 跨精度 max|Δy_hat|=0.0; 瓶頸為高QP飽和(64ch)與像素域Refinement拖慢解碼(12.26 FPS)",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.2",
        "date": "2026-12-09",
        "status": "Completed",
        "base_model": "DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "EdgeFE(128ch DSC) + EdgeEnc 放寬瓶頸 64->96ch (out_proj 96->128)，Edge 僅增 +0.07 GMACs",
        "cloud_arch": "移除 1080p 像素域 Refinement; 改為 1/8 特徵域 QP-Aware FeatureRefinementNet (FiLM + 4x NAFBlock @128ch, 15.27 GMACs)",
        "freeze_policy": "S1: 僅訓 EdgeEncoder; S2: 解凍 decoder + recon_generation_net + y_prior_fusion + y_spatial_prior (差異化 LR 2e-5, 維持 FP32 熵邊界)",
        "loss_and_train": "S1: Latent KD (seq=3); S2: YUV 6:1:1 加權 MSE + 指數時域 P-frame 權重 τ=1.2 (MobileNVC) + 完整 seq_len=7 (Vimeo-90K)",
        "dataset_epochs": "Vimeo-90K (64,612 clips, 256x256) | S1:5 Ep (seq=3) + S2:12 Ep (seq=7)",
        "train_hours": 10.29,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.2/Asymmetric_DCVC-RT_v.2_stage2_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.2/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.2",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.2" / "Asymmetric_DCVC-RT_v.2_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.2" / "Asymmetric_DCVC-RT_v.2_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.2" / "Asymmetric_DCVC-RT_v.2_train_log_stage2.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "Edge 46.04 GMACs (-74.67%) 符合 21 TOPS; Dec FPS 12.26->18.18 (+48.3%); 亮度 Y BD-Rate 大降 +45.55%->+12.69% (-0.38 dB); 但 6:1:1 使 MSE 放大 1.8x 且未等比調降 lambda，導致 bpp 右移 2x 且 U/V 降 2.0~2.6 dB (YUV420 BD-Rate +69.62%)",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.2.1",
        "date": "2026-12-09",
        "status": "Completed",
        "base_model": "Asymmetric_DCVC-RT_v.2 (stage2_best.pth)",
        "edge_arch": "沿用 v.2 (EdgeFE 128ch + EdgeEnc 96ch DSC，46.04 GMACs，0 算力增加)",
        "cloud_arch": "沿用 v.2 (1/8 特徵域 QPFeatureRefinementNet 128ch x4, 15.27 GMACs)",
        "freeze_policy": "承續 v.2 解凍雲端 decoder + recon + 熵先驗 (差異化低 LR: Edge 3e-5, Cloud 1e-5)",
        "loss_and_train": "接續 v.2 微調: YUV 均衡權重 2:1:1 + λ 校準 [55, 5000] + τ=1.2 + seq_len=7",
        "dataset_epochs": "Vimeo-90K (64,612 clips, 256x256, seq=7) | 接續 v.2 微調 5 Ep",
        "train_hours": 3.94,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.2.1/Asymmetric_DCVC-RT_v.2.1_stage2_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.2.1/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.2.1",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.2.1" / "Asymmetric_DCVC-RT_v.2.1_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.2.1" / "Asymmetric_DCVC-RT_v.2.1_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.2.1" / "Asymmetric_DCVC-RT_v.2.1_train_log_stage2.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "YUV420 BD-Rate 降至 +56.29% (-1.29 dB) 創歷代最佳 (較 v.2 改善 -13.33%、較 v.1 改善 -5.02%); U/V 救回 +0.93~1.46 dB; max|Δy_hat|=0.0",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.3",
        "date": "2026-12-10",
        "status": "Completed",
        "base_model": "DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "真非對稱解耦: EdgeFE(128ch)+EdgeEnc(96ch)+LightStateUpdater(128ch DSC, +11.27G)，完整閉環 57.31 GMACs (-77.29%, 0 隱藏 CloudDecoder)",
        "cloud_arch": "獨立 CloudDPB + Cloud-Heavy 擴容合成網路 (Multi-Frame 4x4 Window Cross-Attention WCA-4 + 6x NAFBlock @192ch QP-FiLM, 416.07 GMACs)",
        "freeze_policy": "S1: Multi-Point KD (y + ctx_t); S2: 全雲端聯合微調 (Edge/WCA 1e-4, Cloud 2e-5) + S3 長序列 seq=16 (vimeo_32) 微調",
        "loss_and_train": "S1: Multi-Point KD (y+ctx_t); S2/S3: DCVC-RT 官方 0.5*YUV+0.5*RGB 雙空間 Loss + τ=1.2/1.1 + seq_len=7->16",
        "dataset_epochs": "Vimeo-90K (S1:5Ep seq=3, S2:10Ep seq=7) + Vimeo-32 (S3:2Ep seq=16)",
        "train_hours": 15.83,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.3/Asymmetric_DCVC-RT_v.3_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.3/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.3",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.3" / "Asymmetric_DCVC-RT_v.3_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3" / "Asymmetric_DCVC-RT_v.3_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3" / "Asymmetric_DCVC-RT_v.3_train_log_stage2.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "實機編碼暴衝 88.33 FPS (最高 91.4 FPS, 原版 2.0x 速度!); Dec 升至 21.27 FPS; 完整邊端閉環僅 57.31 GMACs (-77.29%) 符合 21 TOPS; U/V 徹底救回 (+1.8~2.6 dB); max|Δy_hat|=0.0; 因 Light-DPB 僅 1 層且 S2 僅 10 Ep 未收斂完 + Dual RGB Loss 未降 λ，BD-Rate 為 +129.23% vs DCVC-RT (仍贏 H.264 約 -35%~-38% 並打平 x265 medium)",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.3.1",
        "date": "2026-12-11",
        "status": "Completed",
        "base_model": "DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "強化型真非對稱解耦: EdgeFE(part1 3x)+EdgeEnc(96ch)+EdgeLightStateUpdater(3x DSC + QP調變 q_light_dec + 空間 ctx_t_head)，完整閉環 75.11 GMACs (-70.23%, <21 TOPS)",
        "cloud_arch": "獨立 CloudDPB + Cloud-Heavy 擴容 (Multi-Frame WCA-4 + 6x NAFBlock @192ch QP-FiLM, 416.07 GMACs)",
        "freeze_policy": "S1: Multi-Point + Rate-Aware KD (y + 1.0*ctx_t + 0.15*bpp); S2: 全雲端聯合微調 (Edge/WCA 1.5e-4, Cloud 3e-5, 15 Ep)",
        "loss_and_train": "S1: Rate-Aware Multi-Point KD (seq=3, 6 Ep); S2: 0.75*YUV+0.25*RGB 雙空間 Loss + 校準 λ[40, 4200] + τ=1.2 + seq_len=7 (15 Ep)",
        "dataset_epochs": "Vimeo-90K (64,612 clips, 256x256) | S1:6 Ep (seq=3) + S2:15 Ep (seq=7)",
        "train_hours": 12.79,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.3.1/Asymmetric_DCVC-RT_v.3.1_stage2_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.3.1/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.3.1",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.3.1" / "Asymmetric_DCVC-RT_v.3.1_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.1" / "Asymmetric_DCVC-RT_v.3.1_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.1" / "Asymmetric_DCVC-RT_v.3.1_train_log_stage2.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "完整閉環 75.11G (-70.2%, Enc 70.56 FPS / Dec 25.55 FPS, max|Δy_hat|=0.0); 亮度 PSNR-Y BD-Rate 較 v.3 暴降一半 (+97.77%->+48.98%, 贏 x265 veryslow -19.85% / x265 med -27.19% / x264 veryslow -60.28%!); 診斷出兩大瓶頸導致 YUV420 停在 +132.16%: (1) 未跑 seq=16 長序列導致 F8~F31 色度 U/V 漂移暴跌 -10.8 dB; (2) Edge(light_dpb) 與凍結 Cloud(cloud_dpb) 條件狀態分離造成 F2 起 -1.1 dB 斷層",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.3.2",
        "date": "2026-12-12",
        "status": "Completed",
        "base_model": "Asymmetric_DCVC-RT_v.3.1 (stage2_best.pth)",
        "edge_arch": "沿用 v.3.1 真閉環架構 (EdgeFE 3x + EdgeEnc 96ch + QP LightUpdater 3x，完整閉環 75.11 GMACs，0 額外邊端算力)",
        "cloud_arch": "新增雲端 CloudContextFusion (融合 Edge ctx_edge 與 Cloud ctx) + 解凍 Cloud FE + WCA-4 + 6x192ch (418.78 GMACs)",
        "freeze_policy": "S2/S3 承續 v.3.1 溫啟動全雲端微調 (含 CloudContextFusion + Cloud FE/adaptor_i/p/q_feature，Edge 1e-4/5e-5, Cloud 1.5e-5/1e-5)",
        "loss_and_train": "S2: 0.5*YUV+0.5*RGB + λ[35,3800] + 0.2*ctx_t 對齊 (seq=7, 8 Ep); S3: 長序列防色度漂移 (vimeo_32 seq=16, 4 Ep, eff B=8)",
        "dataset_epochs": "接續 v.3.1 (21 Ep) + Vimeo-90K S2:8 Ep (seq=7) + Vimeo-32 S3:4 Ep (seq=16) = 累計 33 Ep",
        "train_hours": 11.27,
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.3.2/Asymmetric_DCVC-RT_v.3.2_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.3.2/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.3.2",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.3.2" / "Asymmetric_DCVC-RT_v.3.2_benchmark_results.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.2" / "Asymmetric_DCVC-RT_v.3.2_train_log_stage2.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.2" / "Asymmetric_DCVC-RT_v.3.2_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "首個完整閉環 <21 TOPS (75.11G, Enc 71.38 FPS = 1.59x原版, Dec 25.36 FPS, max|Δy_hat|=0.0) 全面大贏 H.264/H.265 之版本! YUV420 BD-Rate 較 v.3.1 暴降 -41.35% (+132.16%->+90.81%); 色度 U/V 救回 +3.2~4.5 dB; YUV420 贏 x264 veryslow -50.75% / x265 medium -18.59% / x265 veryslow -12.78%",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.3.3",
        "date": "2026-12-12",
        "status": "In Progress",
        "base_model": "Asymmetric_DCVC-RT_v.3.2 (stage3_best.pth)",
        "edge_arch": "沿用 v.3.2 真閉環架構 (完整閉環 75.11 GMACs，0 額外邊端算力，<21 TOPS)",
        "cloud_arch": "沿用 v.3.2 (CloudContextFusion + 解凍 Cloud FE + WCA-4 + 6x192ch, 418.78 GMACs)",
        "freeze_policy": "承續 v.3.2 (33 Ep) 全雲端聯合微調 + 凍結官方 DMCI 產生真實壓縮 I-frame",
        "loss_and_train": "修正 3 大 96 幀漂移根因: 真實 DMCI I-frame + 官方層級 index_map/lambda(curr_qp) + t=9 雲端 use_ada_i 刷新訓練 + 15% 靜態/慢動作增強",
        "dataset_epochs": "BVI-DVC(x4) + BVI-AOM(x4) + Vimeo-32(x1) (36,925 clips) | S2:6 Ep (seq=9) + S3:3 Ep (seq=17, eff B=8)",
        "train_hours": "Running",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.3.3/Asymmetric_DCVC-RT_v.3.3_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.3.3/",
        "git_ref": "branch: asymmetric-dcvc (v.3.3)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.3.3" / "Asymmetric_DCVC-RT_v.3.3_benchmark_results.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.3" / "Asymmetric_DCVC-RT_v.3.3_train_log_stage2.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.3.3" / "Asymmetric_DCVC-RT_v.3.3_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "針對 23 序列 96 幀診斷精準修復: DMCI 真實 I-frame + 層級 λ(curr_qp) 關鍵 P 幀銳化 + BVI-DVC/AOM 銳利靜態素材 + use_ada_i 刷新對齊，目標讓 5 大資料集 96 幀全面壓贏 H.264/H.265",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.4",
        "date": "2026-12-13",
        "status": "Queued (Auto-Starts After v.3.3)",
        "base_model": "Asymmetric_DCVC-RT_v.3.3 (stage3_best.pth)",
        "edge_arch": "LSQ W8A8 INT8 QAT (EdgeContextualEncoder 量化感知訓練，直上 Xavier NX 21 TOPS INT8 Tensor Core) + 75.11G 閉環",
        "cloud_arch": "跨平台確定性邊界 (INT16 K=512 固定點網格 + MLVC 顯式 64 級 Log-Scale 查表) + CloudContextFusion + WCA-4 (418.78G)",
        "freeze_policy": "承續 v.3.3 進行 INT8 QAT + 跨平台確定性熵邊界聯合微調 (Edge 5e-5/2.5e-5, Cloud 1e-5/8e-6)",
        "loss_and_train": "S2: 4 Ep (seq=9) + S3: 2 Ep (seq=17) 含 DMCI + 層級 λ + BVI/Vimeo-32 + LSQ STE + Deterministic Boundary",
        "dataset_epochs": "BVI-DVC(x4) + BVI-AOM(x4) + Vimeo-32(x1) | S2:4 Ep (seq=9) + S3:2 Ep (seq=17)",
        "train_hours": "Queued",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.4/Asymmetric_DCVC-RT_v.4_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.4/",
        "git_ref": "branch: asymmetric-dcvc (v.4)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.4" / "Asymmetric_DCVC-RT_v.4_benchmark_results.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.4" / "Asymmetric_DCVC-RT_v.4_train_log_stage2.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.4" / "Asymmetric_DCVC-RT_v.4_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "碩論目標二與三核心版本: 解決 ARM (Xavier NX) vs x86 (RTX 5090) 跨平台浮點誤差崩潰 (max|Δy_hat|=0.0) + INT8 LSQ QAT 釋放 Xavier NX 21 TOPS 算力 + 匯出 TensorRT ONNX",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.5",
        "date": "2026-12-15",
        "status": "Completed",
        "base_model": "DCVC-RT (cvpr2025_video.pth.tar)",
        "edge_arch": "看齊 DCVC-RT 架構: 保留官方預訓練滿血 256ch DepthConvBlock Encoder (59.85G, WSiLUChunkAdd) + 精簡 128ch EdgeFE(2+2) + 2層 QP LightUpdater + LSQ W8A8 INT8 QAT (99.15G 完整閉環 / 5.95 TOPS << 21 TOPS INT8)",
        "cloud_arch": "真純整數 INT16->INT32 確定性熵引擎 (96 Conv, 0/31 跨平台崩潰 @ ±2e-3 ARM 漂移) + CloudContextFusion + 解凍 Cloud FE + WCA-4 + 6x192ch (418.78G)",
        "freeze_policy": "S1: Multi-Point Context KD (y+ctx_t+ctx_edge_up+0.1*bpp); S2: 全雲端+DMCI+層級λ+BVI聯合微調; S3: seq=17+刷新+LSQ INT8 QAT",
        "loss_and_train": "S1: Context+Latent KD (5 Ep); S2: DMCI+層級λ(curr_qp)+0.5YUV+0.5RGB+0.2ctx_align (6 Ep, seq=9); S3: 2-GOP+刷新+INT8 QAT (3 Ep, seq=17)",
        "dataset_epochs": "Vimeo-90K (S1:5Ep) + BVI-DVC(x4)/BVI-AOM(x4)/Vimeo-32(x1) (S2:6Ep seq=9 + S3:3Ep seq=17)",
        "train_hours": "15.4 hr",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.5/Asymmetric_DCVC-RT_v.5_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.5/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.5 (1084807)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.5" / "Asymmetric_DCVC-RT_v.5_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.5" / "Asymmetric_DCVC-RT_v.5_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.5" / "Asymmetric_DCVC-RT_v.5_train_log_stage2.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.5" / "Asymmetric_DCVC-RT_v.5_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "23序列96f全面擊敗x264(-31.16%, 23/23全勝), 逼近x265(+5.31%, 14/23勝, HEVC-B 0.00%/C -4.42%/D -21.93%); Pure-INT16 0/31錯幀",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.6",
        "date": "2026-12-17",
        "status": "Completed (靜態門控消融版)",
        "base_model": "Asymmetric_DCVC-RT_v.5 (Warm-Start) + DCVC-RT",
        "edge_arch": "MLVC 門控殘差記憶 GatedLightStateUpdater (3-blk + HardSigmoid Gate) + 膨脹大感受野 EdgeFE(2+4, d=1,2) + 預訓練 256ch Encoder + LSQ INT8 QAT (113.17G / 6.79 TOPS << 21 TOPS)",
        "cloud_arch": "真純整數 INT16->INT32 門控記憶+熵引擎 (112 Conv, 0/31 錯幀但幅值溢位) + CloudContextFusion + 解凍 Cloud FE + WCA-4 + 6x192ch (418.78G)",
        "freeze_policy": "承續 v.5_stage2 暖啟動: S1: 3Ep KD; S2: 6Ep DMCI+層級λ+25%靜態增強; S3: 4Ep seq=17+刷新+LSQ INT8 QAT",
        "loss_and_train": "S1: Multi-Point KD (3 Ep, seq=3); S2: DMCI+層級λ+25% static_prob (6 Ep, seq=9); S3: 2-GOP+刷新+25% static_prob+INT8 QAT (4 Ep, seq=17)",
        "dataset_epochs": "Vimeo-90K (S1:3Ep) + BVI-DVC(x4)/BVI-AOM(x4)/Vimeo-32(x1) (S2:6Ep seq=9 + S3:4Ep seq=17)",
        "train_hours": "19.3 hr",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.6/Asymmetric_DCVC-RT_v.6_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.6/",
        "git_ref": "tag: Asymmetric_DCVC-RT_v.6 (6df86d3)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.6" / "Asymmetric_DCVC-RT_v.6_benchmark_results.json",
        "stage1_log": EXP_DIR / "Asymmetric_DCVC-RT_v.6" / "Asymmetric_DCVC-RT_v.6_train_log_stage1.json",
        "stage2_log": EXP_DIR / "Asymmetric_DCVC-RT_v.6" / "Asymmetric_DCVC-RT_v.6_train_log_stage2.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.6" / "Asymmetric_DCVC-RT_v.6_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "消融實證: 門控記憶讓靜態會議 Class E 大省 -17.24% (+30.84%->+13.60%), 但動態變慢 (5集 +7.85% vs x265) 且純整數門控累積溢位",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.5.1",
        "date": "2026-12-17",
        "status": "In Progress",
        "base_model": "Asymmetric_DCVC-RT_v.5 (零架構膨脹純權重長序列精煉)",
        "edge_arch": "完全維持 v.5 最優邊端結構 (99.15G / 5.95 TOPS << 21 TOPS, 51.6 FPS, 0 額外算力, 100% 無損 Pure-INT16)",
        "cloud_arch": "真純整數 INT16->INT32 確定性熵引擎 (96 Conv, 無損 0/31 錯幀) + CloudContextFusion + 解凍 Cloud FE + WCA-4 + 6x192ch (418.78G)",
        "freeze_policy": "承續 v.5_stage3_best 接續精煉: 3-GOP 長序列 (seq=25) + 4-Step Unrolled BPTT (同時回傳 Edge+Cloud 4 幀誤差) + LSQ INT8 QAT",
        "loss_and_train": "S3-Refine: DMCI+層級λ(curr_qp)+0.65*YUV(4:1:1)+0.35*RGB+0.2*ctx_align+4-step BPTT+隨機 t=9/17 刷新+18%靜態增強 (3 Ep, seq=25)",
        "dataset_epochs": "BVI-DVC(x4)/BVI-AOM(x4)/Vimeo-32(x1) (seq=25, 3 Ep; 累計 6 Ep 長序列 QAT)",
        "train_hours": "Running",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.5.1/Asymmetric_DCVC-RT_v.5.1_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.5.1/",
        "git_ref": "branch: asymmetric-dcvc (v.5.1)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.5.1" / "Asymmetric_DCVC-RT_v.5.1_benchmark_results.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.5.1" / "Asymmetric_DCVC-RT_v.5.1_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "零算力膨脹衝刺 5 大資料集 23 序列 96 幀全面壓贏 H.265 (<0%): 3-GOP seq=25 + 4-step BPTT + YUV(4:1:1)+RGB 對齊評測指標 + 完整 Jetson Xavier NX 部署套件",
    },
    {
        "version": "Asymmetric_DCVC-RT_v.7",
        "date": "2026-12-22",
        "status": "Queued (等待 NVML 重啟即跑)",
        "base_model": "Asymmetric_DCVC-RT_v.5.1 + DCVC-UF SEM",
        "edge_arch": "v.5 最優邊端主幹 (99.15G / 5.95 TOPS << 21 TOPS, LSQ INT8 QAT) + DCVC-UF 單步尺度熵模型 SEM (σ 單步解耦, rANS 同步次數減半)",
        "cloud_arch": "路線 2+3+6 終極融合: 局部共享路徑 Pure-INT16 (96 Conv, 單一 σ 確定性邊界) + 64 階對數域尺度 LUT + CloudDecoder FP32 + WCA-Large (418.78G)",
        "freeze_policy": "承續 v.5.1_stage3_best 暖啟動: 3-GOP seq=25 + 4-Step BPTT + SEM σ 單步解耦微調 (3 Ep) + LSQ INT8 QAT",
        "loss_and_train": "S3-SEM: DMCI+層級λ(curr_qp)+0.65*YUV(4:1:1)+0.35*RGB+4-step BPTT+SEM Single-Step Scale (3 Ep, seq=25)",
        "dataset_epochs": "BVI-DVC(x4)/BVI-AOM(x4)/Vimeo-32(x1) (seq=25, 3 Ep; 累計 9 Ep 長序列 QAT)",
        "train_hours": "Queued",
        "ckpt_path": "checkpoints/Asymmetric_DCVC-RT_v.7/Asymmetric_DCVC-RT_v.7_stage3_best.pth",
        "artifact_dir": "experiments/Asymmetric_DCVC-RT_v.7/",
        "git_ref": "branch: asymmetric-dcvc (v.7)",
        "benchmark_json": EXP_DIR / "Asymmetric_DCVC-RT_v.7" / "Asymmetric_DCVC-RT_v.7_benchmark_results.json",
        "stage3_log": EXP_DIR / "Asymmetric_DCVC-RT_v.7" / "Asymmetric_DCVC-RT_v.7_train_log_stage3.json",
        "json_key": "asymmetric_dcvc_fp16_enc",
        "is_baseline": False,
        "notes": "融合 DCVC-UF Sec.3.4 單步 σ 熵解耦 (SEM) + 路線 2+3+6 跨平台引擎: 單次 rANS 讀寫減半 Xavier NX 同步延遲，同時維持 5.95 TOPS 與 0/31 跨平台零誤差",
    },
]

ROADMAP_ROWS = [
    (
        "Asymmetric_DCVC-RT_v.1",
        "Completed",
        "DCVC-RT Baseline",
        "0.5x 剪枝(64ch) + DSC + 凍結雲端 + 像素域 RefinementNet (S1:10Ep, S2:20Ep, seq=3)",
        "45.97 GMACs (-74.71%)",
        "vs DCVC-RT: YUV +61.31% / Y +45.55% | 已贏 x264 / x265 / HM-16.25",
    ),
    (
        "Asymmetric_DCVC-RT_v.2",
        "Completed",
        "MobileNVC + Distributed-DVC + DNVC-FC",
        "Edge 96ch + 1/8 特徵域 QP-Aware Refinement + 解凍雲端 + YUV 6:1:1 + τ=1.2 + seq_len=7",
        "46.04 GMACs (-74.67%)",
        "亮度 Y BD-Rate 大降 +45.55%->+12.69% (-0.38 dB); Dec 18.18 FPS; 待修 U/V 與 λ 偏移",
    ),
    (
        "Asymmetric_DCVC-RT_v.2.1",
        "Completed",
        "v.2 診斷精準校準",
        "承續 v.2 微調 5 Ep: YUV 2:1:1 色度均衡 + λ 校準 [55, 5000] + τ=1.2 + seq_len=7",
        "46.04 GMACs (0 額外算力)",
        "YUV420 BD-Rate +56.29% (-1.29 dB, 歷代最佳) / max|Δy_hat|=0.0",
    ),
    (
        "Asymmetric_DCVC-RT_v.3",
        "Completed (真閉環解耦)",
        "DCVC-RT Tab.5/8 + Distributed-DVC + DNVC-FC + WCA-4 + DCVC-UF",
        "邊端徹底移除重型 Decoder/FE 閉環 (Light-DPB 1層) + 雲端擴容 (WCA-4 + 6x192ch) + Dual YUV/RGB Loss + vimeo_32 seq=16",
        "完整邊端閉環 57.31 GMACs (-77.29%, 0 隱藏解碼迴圈)",
        "實機 Enc 88.33 FPS (原版 2.0x!) / Dec 21.27 FPS / max|Δy_hat|=0.0 / 贏 H.264 (-38.2%)、打平 x265 medium (-0.31%)",
    ),
    (
        "Asymmetric_DCVC-RT_v.3.1",
        "Completed (亮度突破 + 色度漂移確診)",
        "v.3 精準診斷升級 (QP-Aware 3層 Light-DPB + Rate-Aware KD)",
        "Light-DPB 升至 3層+QP調變 + FE part1 3層 + Stage1 Rate-Aware KD (0.15*bpp) + 0.75*YUV+0.25*RGB + λ[40,4200] + S2 15 Ep",
        "完整邊端閉環 75.11 GMACs (-70.23%, <21 TOPS Xavier NX)",
        "Enc 70.56 FPS / Dec 25.55 FPS; PSNR-Y 暴省一半 (+97.8%->+48.98%, 贏 x265 veryslow -19.85%); 因缺 seq=16 導致 F8 後色度 U/V 漂移拉高 YUV420 (+132.16%)",
    ),
    (
        "Asymmetric_DCVC-RT_v.3.2",
        "Completed (Kimono 32f 贏 H.265)",
        "Distributed-DVC 特徵融合 + DCVC-UF 長序列防漂移",
        "零邊端新增算力(維持 75.11G): 雲端 CloudContextFusion 融合 Edge ctx_edge + 解凍 Cloud FE + 8 Ep seq=7 + 4 Ep vimeo_32 seq=16 + 0.5*RGB + 0.2*ctx_t 對齊",
        "完整邊端閉環 75.11 GMACs (<21 TOPS Xavier NX, 0 額外邊端算力)",
        "Kimono 32f 贏 x265 veryslow -12.78%; 23 序列 96f 評測揭露靜態序列長距離漂移 (缺 DMCI I-frame/層級λ/BVI素材)",
    ),
    (
        "Asymmetric_DCVC-RT_v.3.3",
        "In Progress (96f 泛化與靜態防漂移)",
        "DCVC-RT 層級品質訓練 + BVI-DVC/AOM 多資料集混合",
        "零邊端新增算力(75.11G): 真實 DMCI I-frame + 官方層級 index_map/λ(curr_qp) + t=9 use_ada_i 刷新訓練 + BVI-DVC/AOM+Vimeo-32+15% 靜態增強 (seq=9->17)",
        "完整邊端閉環 75.11 GMACs (<21 TOPS Xavier NX, 71 FPS)",
        "目標根除 96 幀靜態/高頻漂移，讓 UVG + HEVC Class B/C/D/E 5 大資料集全面壓贏 H.264 與 H.265",
    ),
    (
        "Asymmetric_DCVC-RT_v.4",
        "Planned (實機跨平台)",
        "MLVC (顯式Scale+LTR) + DCVC-RT Sec.3/4.5 + MobileNVC LSQ QAT + DCVC-UF SEM",
        "跨平台方案整合(主方案A: MLVC顯式Scale索引傳輸+LTR刷新保留FP16/INT8高速; 主方案B: LSQ INT8 QAT+INT16確定性熵邊界) + SEM單步熵模型 -> Jetson Xavier NX (21 TOPS) 到 RTX 5090 異質實機驗證",
        "Xavier NX 21 TOPS INT8/FP16 實機驗證",
        "目標 Xavier NX 1080p >= 24-30 FPS + 跨平台 max|Δy_hat|=0.0 + 功耗/延遲消融實測",
    ),
    (
        "Asymmetric_DCVC-RT_v.5",
        "Optional (產碩場域)",
        "慧友電子安控情境自適應早退",
        "邊端超輕量幀差閘控 (<0.1 GMACs): 靜止背景走 2-Block 早退路徑、高動態全開 6-Block",
        "動態平均算力再降 30-45%",
        "同等畫質下顯著降低邊端安控攝影機能耗與發熱",
    ),
]


def load_json(path: Optional[Path]) -> Optional[Any]:
    if path and path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def style_sheet(ws, header_fill_hex: str = "1F4E78") -> None:
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color=header_fill_hex, end_color=header_fill_hex, fill_type="solid")
    alt_fill = PatternFill(start_color="F5F8FC", end_color="F5F8FC", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="111111")

    ws.freeze_panes = "B2"
    for r_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=ws.max_row, min_col=1, max_col=ws.max_column), start=1):
        for cell in row:
            cell.border = border
            if r_idx == 1:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.font = body_font
                if r_idx % 2 == 1:
                    cell.fill = alt_fill
                cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[r_idx].height = 28 if r_idx == 1 else 36

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 12
        for cell in ws[col_letter]:
            val = str(cell.value or "")
            longest_line = max((len(line) for line in val.splitlines()), default=0)
            max_len = max(max_len, min(longest_line + 4, 42))
        ws.column_dimensions[col_letter].width = max_len


def build_workbook() -> None:
    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # Sheet 1: Version_Overview
    # ------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Version_Overview"
    headers1 = [
        "版本編號 (Version)",
        "日期",
        "狀態",
        "Edge 編碼端架構改變",
        "Cloud 解碼端架構改變",
        "凍結 / 微調策略",
        "Loss 與訓練方法",
        "訓練資料集與 Epochs",
        "訓練耗時 (hr)",
        "Edge 參數量 (M)",
        "Edge 1080p GMACs",
        "Edge 減算率 (%)",
        "Edge 1080p@30fps (TFLOPS)",
        "Xavier NX 21 TOPS 相容",
        "Cloud 參數量 (M)",
        "Cloud 1080p GMACs",
        "Cloud/Edge 算力比",
        "Kimono BD-Rate (%)",
        "Kimono BD-PSNR (dB)",
        "Avg Enc FPS (5090)",
        "Avg Dec FPS (5090)",
        "跨精度 max|Δy_hat|",
        "Checkpoint 路徑",
        "版本圖表資料夾",
        "Git 標籤/分支",
        "備註與關鍵診斷",
    ]
    ws1.append(headers1)

    for entry in VERSION_CATALOG:
        bench = load_json(entry.get("benchmark_json"))
        status = entry["status"]
        edge_params = edge_gmacs = edge_red = edge_tflops = xavier_ok = "-"
        cloud_params = cloud_gmacs = ratio = "-"
        bd_rate = bd_psnr = avg_enc = avg_dec = max_diff = "-"
        train_hr = entry["train_hours"]

        # Auto-compute train hours from logs if present
        s1_log = load_json(entry.get("stage1_log"))
        s2_log = load_json(entry.get("stage2_log"))
        s3_log = load_json(entry.get("stage3_log"))
        if s1_log or s2_log or s3_log:
            sec = (
                sum(x.get("elapsed_sec", 0.0) for x in (s1_log or []))
                + sum(x.get("elapsed_sec", 0.0) for x in (s2_log or []))
                + sum(x.get("elapsed_sec", 0.0) for x in (s3_log or []))
            )
            if sec > 0:
                train_hr = round(sec / 3600.0, 2)

        if bench:
            if not entry["is_baseline"]:
                status = "Completed"
            comp = bench["complexity"]
            if entry["is_baseline"]:
                edge_params = round(comp["orig_encoder_full"]["params_m"], 3)
                edge_gmacs = round(comp["orig_encoder_full"]["gmacs"], 2)
                edge_red = 0.0
                edge_tflops = round(comp["orig_encoder_full"]["gflops"] * 30.0 / 1000.0, 2)
                xavier_ok = "否 (需 ~35-45 TOPS)"
                cloud_params = 18.611
                cloud_gmacs = 362.45
                ratio = round(cloud_gmacs / edge_gmacs, 2)
                bd_rate = 0.0
                bd_psnr = 0.0
                max_diff = "N/A (FP32)"
            else:
                edge_params = round(comp["edge_encoder_full"]["params_m"], 3)
                edge_gmacs = round(comp["edge_encoder_full"]["gmacs"], 2)
                edge_red = round(comp["edge_macs_reduction_full_pct"], 2)
                edge_tflops = round(comp["edge_encoder_full"]["gflops"] * 30.0 / 1000.0, 2)
                xavier_ok = "是 (符合 21 TOPS)" if edge_gmacs <= 65.0 else "警戒 (>65 GMACs)"
                cloud_params = round(comp["cloud_decoder_total"]["params_m"], 3)
                cloud_gmacs = round(comp["cloud_decoder_total"]["gmacs"], 2)
                ratio = round(comp["asymmetric_compute_ratio"], 2)
                bd_rate = round(bench["bd_rate_pct"], 2) if bench.get("bd_rate_pct") is not None else "-"
                bd_psnr = round(bench["bd_psnr_db"], 2) if bench.get("bd_psnr_db") is not None else "-"

            rows = bench.get(entry["json_key"], [])
            if rows:
                avg_enc = round(sum(r["encoder_fps"] for r in rows) / len(rows), 2)
                avg_dec = round(sum(r["decoder_fps"] for r in rows) / len(rows), 2)
                if not entry["is_baseline"]:
                    max_diff = max(r.get("max_y_hat_abs_diff", 0.0) for r in rows)

        ws1.append(
            [
                entry["version"],
                entry["date"],
                status,
                entry["edge_arch"],
                entry["cloud_arch"],
                entry["freeze_policy"],
                entry["loss_and_train"],
                entry["dataset_epochs"],
                train_hr,
                edge_params,
                edge_gmacs,
                edge_red,
                edge_tflops,
                xavier_ok,
                cloud_params,
                cloud_gmacs,
                ratio,
                bd_rate,
                bd_psnr,
                avg_enc,
                avg_dec,
                max_diff,
                entry["ckpt_path"],
                entry["artifact_dir"],
                entry["git_ref"],
                entry["notes"],
            ]
        )
    style_sheet(ws1, header_fill_hex="1F4E78")

    # ------------------------------------------------------------------
    # Sheet 2: Kimono_1080p_QP_Detail
    # ------------------------------------------------------------------
    ws2 = wb.create_sheet("Kimono_1080p_QP_Detail")
    headers2 = [
        "版本編號 (Version)",
        "測試序列",
        "QP",
        "精度設定",
        "Total Bytes",
        "Bitrate (bpp)",
        "YUV420 PSNR (dB)",
        "Raw PSNR (dB)",
        "Refine Gain (dB)",
        "ΔPSNR vs Official (dB)",
        "PSNR-Y (dB)",
        "PSNR-U (dB)",
        "PSNR-V (dB)",
        "Enc FPS (5090)",
        "Dec FPS (5090)",
        "Enc Latency (ms)",
        "Dec Latency (ms)",
        "max|Δy_hat|",
    ]
    ws2.append(headers2)

    # Cache official baseline PSNR per QP for delta calculation
    v1_bench = load_json(VERSION_CATALOG[0]["benchmark_json"])
    official_psnr_by_qp: Dict[int, float] = {}
    if v1_bench:
        for r in v1_bench.get("official_dcvc_rt", []):
            official_psnr_by_qp[r["qp"]] = r["psnr_db"]

    for entry in VERSION_CATALOG:
        bench = load_json(entry.get("benchmark_json"))
        if not bench:
            continue
        rows = bench.get(entry["json_key"], [])
        for r in rows:
            qp = r["qp"]
            off_psnr = official_psnr_by_qp.get(qp)
            delta_psnr = round(r["psnr_db"] - off_psnr, 2) if (off_psnr is not None and not entry["is_baseline"]) else 0.0
            prec = "FP32 Full" if entry["is_baseline"] else "FP16 Edge -> FP32 Cloud"
            ws2.append(
                [
                    entry["version"],
                    "Kimono 1920x1080 (32f)",
                    qp,
                    prec,
                    r["total_bytes"],
                    round(r["bpp"], 5),
                    round(r["psnr_db"], 2),
                    round(r["psnr_raw_db"], 2) if "psnr_raw_db" in r else round(r["psnr_db"], 2),
                    round(r.get("psnr_refine_gain_db", 0.0), 3),
                    delta_psnr,
                    round(r["psnr_y_db"], 2),
                    round(r["psnr_u_db"], 2),
                    round(r["psnr_v_db"], 2),
                    round(r["encoder_fps"], 2),
                    round(r["decoder_fps"], 2),
                    round(r["avg_enc_ms"], 2),
                    round(r["avg_dec_ms"], 2),
                    r.get("max_y_hat_abs_diff", "N/A"),
                ]
            )
    style_sheet(ws2, header_fill_hex="2E75B6")

    # ------------------------------------------------------------------
    # Sheet 3: Training_History
    # ------------------------------------------------------------------
    ws3 = wb.create_sheet("Training_History")
    headers3 = [
        "版本編號 (Version)",
        "Stage",
        "Epochs",
        "起始 Loss",
        "最佳 Loss (Best Ep)",
        "最終 Loss",
        "起始 Train PSNR (dB)",
        "最終 Train PSNR (dB)",
        "最終 Train bpp",
        "階段耗時 (hr)",
    ]
    ws3.append(headers3)

    for entry in VERSION_CATALOG:
        if entry["is_baseline"]:
            continue
        for stg_idx, key in ((1, "stage1_log"), (2, "stage2_log"), (3, "stage3_log")):
            logs = load_json(entry.get(key))
            if not logs:
                continue
            best_row = min(logs, key=lambda x: x["loss"])
            tot_hr = sum(x.get("elapsed_sec", 0.0) for x in logs) / 3600.0
            ws3.append(
                [
                    entry["version"],
                    f"Stage {stg_idx}",
                    len(logs),
                    round(logs[0]["loss"], 5),
                    f"{best_row['loss']:.5f} (Ep {best_row['epoch']})",
                    round(logs[-1]["loss"], 5),
                    round(logs[0]["psnr"], 2),
                    round(logs[-1]["psnr"], 2),
                    round(logs[-1]["bpp"], 4),
                    round(tot_hr, 2),
                ]
            )
    style_sheet(ws3, header_fill_hex="385723")

    # ------------------------------------------------------------------
    # Sheet 4: Upgrade_Roadmap
    # ------------------------------------------------------------------
    ws4 = wb.create_sheet("Upgrade_Roadmap")
    ws4.append(["版本編號", "狀態", "參考論文依據", "核心改良項目", "Edge 算力預算 (<=21 TOPS)", "目標 / 實測結果"])
    for r in ROADMAP_ROWS:
        ws4.append(list(r))
    style_sheet(ws4, header_fill_hex="7F6000")

    # ------------------------------------------------------------------
    # Sheet 5: H264_H265_Comparison (Auto-populated from traditional_baselines)
    # ------------------------------------------------------------------
    trad_json = load_json(EXP_DIR / "traditional_baselines" / "kimono_h264_h265_results.json")
    if trad_json:
        ws5 = wb.create_sheet("H264_H265_Comparison")
        ws5.append([
            "對照基準 (Traditional Anchor)",
            "神經編碼模型 (Model)",
            "YUV420 BD-Rate (%)",
            "YUV420 BD-PSNR (dB)",
            "PSNR-Y BD-Rate (%)",
            "PSNR-Y BD-PSNR (dB)",
            "測試條件",
        ])
        for anc, mdict in trad_json.get("bd_comparison_vs_traditional", {}).items():
            for mname, vals in mdict.items():
                ws5.append([
                    anc,
                    mname,
                    round(vals["yuv420_bd_rate_pct"], 2) if vals["yuv420_bd_rate_pct"] is not None else "-",
                    round(vals["yuv420_bd_psnr_db"], 2) if vals["yuv420_bd_psnr_db"] is not None else "-",
                    round(vals["psnr_y_bd_rate_pct"], 2) if vals["psnr_y_bd_rate_pct"] is not None else "-",
                    round(vals["psnr_y_bd_psnr_db"], 2) if vals["psnr_y_bd_psnr_db"] is not None else "-",
                    trad_json.get("setting", "Low-Delay Single-I"),
                ])
        style_sheet(ws5, header_fill_hex="833C0C")

    # ------------------------------------------------------------------
    # Sheet 6: Multi_Dataset_96f_Eval (Auto-populated from multi_dataset_eval)
    # ------------------------------------------------------------------
    multi_json = load_json(EXP_DIR / "multi_dataset_eval" / "multi_dataset_benchmark_results.json")
    if multi_json:
        ws6 = wb.create_sheet("Multi_Dataset_96f_Eval")
        ws6.append([
            "對照基準 (Anchor)",
            "神經編碼模型 (Model)",
            "UVG (1080p×7)",
            "HEVC-B (1080p×5)",
            "HEVC-C (480p×4)",
            "HEVC-D (240p×4)",
            "HEVC-E (720p×3)",
            "5大資料集平均 YUV420 BD-Rate (%)",
            "5大資料集平均 PSNR-Y BD-Rate (%)",
            "測試條件",
        ])
        ds_sum = multi_json.get("dataset_summary", {})
        ov_sum = multi_json.get("overall_5dataset_avg", {})
        ds_order = ["UVG", "HEVC_ClassB", "HEVC_ClassC", "HEVC_ClassD", "HEVC_ClassE"]
        for anc in ("H.265_x265_medium", "H.264_x264_medium", "Official_DCVC-RT"):
            avail_models = list(ov_sum.get(anc, {}).keys())
            for mname in avail_models:
                row_vals = [anc, mname]
                for d in ds_order:
                    v = ds_sum.get(d, {}).get(anc, {}).get(mname, {}).get("yuv420_bd_rate")
                    row_vals.append(round(v, 2) if v is not None else "-")
                ov_yuv = ov_sum.get(anc, {}).get(mname, {}).get("yuv420_bd_rate")
                ov_y = ov_sum.get(anc, {}).get(mname, {}).get("psnr_y_bd_rate")
                row_vals.append(round(ov_yuv, 2) if ov_yuv is not None else "-")
                row_vals.append(round(ov_y, 2) if ov_y is not None else "-")
                row_vals.append(multi_json.get("setting", "96f Low-Delay Single-I"))
                ws6.append(row_vals)
        style_sheet(ws6, header_fill_hex="4A235A")

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    print(f"[Registry] Saved master Excel workbook: {OUT_XLSX}")


if __name__ == "__main__":
    build_workbook()
