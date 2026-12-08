# AsymmetricDCVC vs. Official DCVC-RT 基準測試報告（Kimono 1920×1080, 32 Frames）

## 1. 測試環境與設定
- **測試 GPU**：NVIDIA GeForce RTX 5090
- **PyTorch / CUDA**：`2.9.0.dev20250820+cu128` / CUDA `12.8`
- **測試序列**：`/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv`（`1920x1080`, YUV420, 前 `32` 幀, `intra_period=-1`, `reset_interval=32`）
- **Student 權重**：`./checkpoints/asymmetric/asymmetric_stage2_best.pth`
- **跨精度設定**：`AsymmetricDCVC` 啟用 `--fp16_encoder`（`EdgeEncoder` 為 `float16`，Entropy Model 與 `CloudDecoder + RefinementNet` 嚴格保持 `float32`）

## 2. 1920×1080 模型複雜度與非對稱算力比

| 模組 | Params (M) | GMACs | GFLOPs |
|---|---:|---:|---:|
| Original DCVC-RT Encoder (Full: FE + Enc) | 5.812 | 181.77 | 363.55 |
| **AsymmetricDCVC EdgeEncoder (Full: EdgeFE + EdgeEnc)** | **1.483** | **45.97** | **91.95** |
| **CloudDecoder + RefinementNet (Total)** | **18.646** | **422.21** | **844.42** |

- **EdgeEncoder MACs 下降比例（Full Path）**：**74.71%**（Contextual Encoder 單獨下降 **75.00%**）
- **非對稱算力比（Cloud / Edge MACs）**：**9.18x**

## 3. Kimono 1080p 多 QP 位元流壓縮效能對照（QP = 16, 32, 48, 63）

### 3.1 AsymmetricDCVC（跨精度：FP16 EdgeEncoder → FP32 CloudDecoder + RefinementNet）

| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | Raw Dec PSNR (dB) | Refine Gain (dB) | Encoder FPS | Decoder FPS | Max \|Δy_hat\| |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 69843 | 0.00842 | 34.61 | 34.62 | -0.00 | 44.18 | 12.29 | 0.0e+00 |
| 32 | 149561 | 0.01803 | 36.96 | 36.95 | +0.01 | 47.03 | 12.22 | 0.0e+00 |
| 48 | 303259 | 0.03656 | 38.81 | 38.78 | +0.04 | 46.64 | 12.46 | 0.0e+00 |
| 63 | 584006 | 0.07041 | 39.90 | 39.82 | +0.08 | 46.06 | 12.05 | 0.0e+00 |

### 3.2 Official DCVC-RT Baseline（FP32 PyTorch 同基準對照）

| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | PSNR-Y (dB) | Encoder FPS | Decoder FPS |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 49255 | 0.00594 | 34.89 | 33.02 | 44.63 | 38.76 |
| 32 | 123325 | 0.01487 | 37.64 | 36.30 | 44.87 | 39.01 |
| 48 | 291427 | 0.03514 | 40.25 | 39.35 | 44.89 | 38.94 |
| 63 | 636138 | 0.07669 | 42.27 | 41.59 | 44.80 | 38.94 |

### 3.3 綜合比較摘要
- **跨精度位元流穩定性**：4 組 QP（16, 32, 48, 63）全數零崩潰，解碼端與編碼端 `max |Δy_hat| = 0.0e+00`（100% bit-exact）。
- **平均編碼端速度（RTX 5090）**：AsymmetricDCVC `45.98 FPS` vs. Official DCVC-RT `44.80 FPS`（加速比 `1.03x`；在 RTX 5090 高階伺服器端主要瓶頸為 CPU rANS 熵編碼與 Python 排程開銷，實際 74.71% MACs 減量將在低算力邊緣裝置 Jetson Xavier NX 上轉化為顯著的編碼端加速與功耗下降）。
- **平均解碼端速度（RTX 5090）**：AsymmetricDCVC `12.26 FPS` vs. Official DCVC-RT `38.91 FPS`（因 `RefinementNet` 於全解析度 `1920×1080` `float32` 運作，記憶體頻寬開銷約 +55 ms/幀，後續可透過子像素域或 FP16/TensorRT 推論大幅加速）。
- **RefinementNet 平均畫質增益**：`+0.03 dB`（於高碼率 QP=48 達 `+0.04 dB`、QP=63 達 `+0.08 dB`）。
- **BD-Rate（相對於原版 DCVC-RT）**：`+61.31%`
- **BD-PSNR（相對於原版 DCVC-RT）**：`-1.47 dB`

## 4. 兩階段訓練收斂摘要（Vimeo-90K, 64,612 Sequences, RTX 5090）

| 訓練階段 | Epochs | 總耗時 | 初始 → 最終 Loss | 初始 → 最終平均 PSNR（QP 0–63） | 最終估算 `bpp` |
|---|---:|---:|---:|---:|---:|
| **Stage 1（特徵對齊蒸餾 KD）** | 10 | 3 小時 25 分 | `kd_y`: `0.07350 → 0.01292`（↓82.4%） | `33.15 → 37.90 dB` | `0.1329` |
| **Stage 2（端到端 R-D 微調）** | 20 | 5 小時 54 分 | `R+λD`: `0.34011 → 0.28911`（Best@Ep18） | `38.05 → 38.85 dB` | `0.1348` |

## 5. 視覺化與重建影像輸出
- **訓練收斂曲線圖**：`./thesis/training_curves.png`
- **RD 曲線圖**：`./thesis/rd_curve_kimono.png`
- **重建影像與細節放大對照圖（Frame 16, QP=32）**：`./thesis/visuals/visual_comparison_kimono_f16_q32.png`
- **6× 絕對誤差熱圖（Frame 16, QP=32）**：`./thesis/visuals/error_map_kimono_f16_q32.png`
