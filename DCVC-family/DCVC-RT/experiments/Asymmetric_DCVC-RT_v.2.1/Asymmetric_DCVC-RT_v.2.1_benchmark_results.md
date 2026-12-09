# AsymmetricDCVC vs. Official DCVC-RT 基準測試報告（Kimono 1920×1080, 32 Frames）

## 1. 測試環境與設定
- **測試 GPU**：NVIDIA GeForce RTX 5090
- **PyTorch / CUDA**：`2.9.0.dev20250820+cu128` / CUDA `12.8`
- **測試序列**：`/workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv`（`1920x1080`, YUV420, 前 `32` 幀, `intra_period=-1`, `reset_interval=32`）
- **Student 權重**：`./checkpoints/Asymmetric_DCVC-RT_v.2.1/Asymmetric_DCVC-RT_v.2.1_stage2_best.pth`
- **跨精度設定**：`AsymmetricDCVC` 啟用 `--fp16_encoder`（`EdgeEncoder` 為 `float16`，Entropy Model 與 `CloudDecoder + RefinementNet` 嚴格保持 `float32`）

## 2. 1920×1080 模型複雜度與非對稱算力比

| 模組 | Params (M) | GMACs | GFLOPs |
|---|---:|---:|---:|
| Original DCVC-RT Encoder (Full: FE + Enc) | 5.812 | 181.77 | 363.55 |
| **AsymmetricDCVC EdgeEncoder (Full: EdgeFE + EdgeEnc)** | **1.491** | **46.04** | **92.08** |
| **CloudDecoder + RefinementNet (Total)** | **19.171** | **377.72** | **755.45** |

- **EdgeEncoder MACs 下降比例（Full Path）**：**74.67%**（Contextual Encoder 單獨下降 **74.89%**）
- **非對稱算力比（Cloud / Edge MACs）**：**8.20x**

## 3. Kimono 1080p 多 QP 位元流壓縮效能對照（QP = 16, 32, 48, 63）

### 3.1 AsymmetricDCVC（跨精度：FP16 EdgeEncoder → FP32 CloudDecoder + RefinementNet）

| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | Raw Dec PSNR (dB) | Refine Gain (dB) | Encoder FPS | Decoder FPS | Max \|Δy_hat\| |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 100531 | 0.01212 | 35.53 | 35.53 | +0.00 | 34.03 | 16.27 | 0.0e+00 |
| 32 | 206298 | 0.02487 | 37.92 | 37.92 | +0.00 | 33.07 | 16.23 | 0.0e+00 |
| 48 | 404944 | 0.04882 | 39.93 | 39.93 | +0.00 | 33.71 | 16.24 | 0.0e+00 |
| 63 | 735591 | 0.08869 | 41.37 | 41.37 | +0.00 | 32.53 | 15.38 | 0.0e+00 |

### 3.2 Official DCVC-RT Baseline（FP32 PyTorch 同基準對照）

| QP | Bitstream (Bytes) | bpp | YUV PSNR (dB) | PSNR-Y (dB) | Encoder FPS | Decoder FPS |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 49255 | 0.00594 | 34.89 | 33.02 | 32.95 | 28.47 |
| 32 | 123325 | 0.01487 | 37.64 | 36.30 | 32.79 | 28.38 |
| 48 | 291427 | 0.03514 | 40.25 | 39.35 | 32.94 | 28.67 |
| 63 | 636138 | 0.07669 | 42.27 | 41.59 | 32.69 | 28.50 |

### 3.3 綜合比較摘要
- **跨精度位元流穩定性**：4 組 QP（16, 32, 48, 63）全數零崩潰，解碼端與編碼端 `max |Δy_hat| = 0.0e+00`（100% bit-exact）。
- **平均編碼端速度（RTX 5090）**：AsymmetricDCVC `33.33 FPS` vs. Official DCVC-RT `32.84 FPS`（加速比 `1.01x`）。
- **平均解碼端速度（RTX 5090）**：AsymmetricDCVC `16.03 FPS` vs. Official DCVC-RT `28.50 FPS`。
- **RefinementNet 平均畫質增益**：`+0.00 dB`。
- **BD-Rate（相對於原版 DCVC-RT）**：`+56.29%`
- **BD-PSNR（相對於原版 DCVC-RT）**：`-1.29 dB`

## 4. 視覺化與重建影像輸出
- **RD 曲線圖**：`./experiments/Asymmetric_DCVC-RT_v.2.1/Asymmetric_DCVC-RT_v.2.1_rd_curve_kimono.png`
- **重建影像與細節放大對照圖（Frame 16, QP=32）**：`./experiments/Asymmetric_DCVC-RT_v.2.1/visuals/Asymmetric_DCVC-RT_v.2.1_visual_comparison_kimono_f16_q32.png`
