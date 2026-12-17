# Jetson Xavier NX (`eNVP-JNX-IV-V00008`, 8GB, 21 TOPS INT8) 實體部署操作手冊

## 1. 跨平台與邊端架構定案（對應簡報 路線 2 + 路線 3 + 路線 6）
- **私有邊端主幹（路線 3）**：`EdgeContextualEncoder` (`59.85G`) 跑 **LSQ INT8 QAT → TensorRT INT8**，吃滿 Xavier NX `21 TOPS INT8`；輸出直接整數化進 `.bin`，完全免疫 ARM 浮點誤差。
- **局部共享路徑（路線 2 + 選配路線 6）**：雙端共享之 `EdgeFE + LightUpdater + Entropy Model`（96 層捲積）鎖定為 **`PureInt16Conv2d` (`INT16→INT32`, `K_w=512, K_a=512`)**＋選配 64 階對數域尺度查表 (`--use_log_lut`)，保證 ARM (Xavier NX) ↔ x86/CUDA (RTX 5090) **`0/31` 錯幀、`SHA-256` 100% 位元級一致**。
- **私有雲端主幹**：RTX 5090 `CloudDecoder + WCA-Large` (`418.78G`) 維持 **FP32** 滿血還原高畫質。
- **邊端完整閉環算力**：`99.15 GMACs/frame` → 1080p@30fps 僅需 **`5.95 TOPS`**（< Xavier NX 上限 `21 TOPS INT8` 之 1/3）。

## 2. 產出部署套件（於 `exports/Asymmetric_DCVC-RT_v.5.1/`）
- `edge_contextual_encoder_v51_int8qat_1080p.onnx`：私有編碼主幹 ONNX（供 `trtexec --int8 --fp16` 建置引擎）
- `edge_shared_loop_v51_pure_int16_pkg.pt`：局部共享路徑之預量化 `int16/int64` 整數權重包

## 3. 實體上機驗證步驟
### (A) `[DEV端/bash]` Jetson Xavier NX 建置 TensorRT INT8 引擎並量測 FPS / 功耗
```bash
mkdir -p ~/asymmetric_dcvc_edge && cd ~/asymmetric_dcvc_edge
scp -P 222 root@140.118.107.177:/root/DCVC/DCVC-family/DCVC-RT/exports/Asymmetric_DCVC-RT_v.5.1/edge_contextual_encoder_v51_int8qat_1080p.onnx .
scp -P 222 root@140.118.107.177:/root/DCVC/DCVC-family/DCVC-RT/deploy_jetson/build_trt_int8_xavier.sh .
chmod +x build_trt_int8_xavier.sh
bash build_trt_int8_xavier.sh edge_contextual_encoder_v51_int8qat_1080p.onnx
```

### (B) 真實異質端雲位元級零誤差驗證（Xavier NX 編碼 `.bin` → RTX 5090 解碼比對 `y_hat` SHA-256）
- `[DEV端/bash]` Xavier NX 編碼：
```bash
python3 deploy_jetson/verify_heterogeneous_end2end.py --mode edge_encode \
  --ckpt checkpoints/Asymmetric_DCVC-RT_v.5.1/Asymmetric_DCVC-RT_v.5.1_stage3_best.pth \
  --yuv Kimono_1920x1080_24.yuv --width 1920 --height 1080 --frames 32 --qp 32 --out_dir ./xavier_out
```
- `[Server端/container]` RTX 5090 解碼與 SHA-256 驗算（收到 `xavier_out/` 後執行）：
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /opt/miniconda3/envs/py312/bin/python \
  deploy_jetson/verify_heterogeneous_end2end.py --mode cloud_decode \
  --ckpt checkpoints/Asymmetric_DCVC-RT_v.5.1/Asymmetric_DCVC-RT_v.5.1_stage3_best.pth \
  --yuv /workspace/G/Jem_Test_Sequence/ClassB/Kimono_1920x1080_24.yuv \
  --width 1920 --height 1080 --frames 32 --qp 32 --in_dir ./xavier_out
```
- **預期輸出**：`Bit-Exact SHA256 Mismatches: 0/31`（100% 位元級一致零崩潰）。
- **成功** → 將 FPS、延遲、功耗與 `0/31` SHA-256 紀錄寫入論文第四章。
- **失敗（若 `trtexec` 提示 `--workspace` 棄用）** → 將腳本內 `--workspace=2048` 改為 `--memPoolSize=workspace:2048MiB`。
