# Jetson Xavier NX (`eNVP-JNX-IV-V00008`, 8GB, 21 TOPS INT8) 實體部署操作手冊

## 1. 邊端模型規格（`v.5` / `v.5.1`）
- **邊端完整閉環算力**：`99.15 GMACs/frame` → 1080p@30fps 僅需 **`5.95 TOPS`**（< Xavier NX 上限 `21 TOPS INT8` 之 1/3）。
- **已導出靜態 1080p ONNX**：
  - `v.5`：`exports/Asymmetric_DCVC-RT_v.5/edge_contextual_encoder_v5_int8qat_1080p.onnx` (`8.01 MB`)
  - `v.5.1`：`exports/Asymmetric_DCVC-RT_v.5.1/edge_contextual_encoder_v51_int8qat_1080p.onnx`（訓練完成後自動產出）
- **跨平台零誤差機制**：Edge GPU (TensorRT INT8) 跑 `EdgeContextualEncoder`；熵模型與輕量狀態迴路採 `PureInt16Conv2d` (`K_w=512, K_a=512`)，保證 ARM (Xavier NX) → x86/CUDA (RTX 5090) `max|Δy_hat| = 0.0`、`0/31` 錯幀。

## 2. 實體上機步驟（於 `[DEV端/bash]` Jetson Xavier NX 執行）
```bash
# 步驟 1：從實驗室伺服器下載 ONNX 與建置腳本
mkdir -p ~/asymmetric_dcvc_edge && cd ~/asymmetric_dcvc_edge
scp -P 222 root@140.118.107.177:/root/DCVC/DCVC-family/DCVC-RT/exports/Asymmetric_DCVC-RT_v.5/edge_contextual_encoder_v5_int8qat_1080p.onnx .
scp -P 222 root@140.118.107.177:/root/DCVC/DCVC-family/DCVC-RT/deploy_jetson/build_trt_int8_xavier.sh .

# 步驟 2：一鍵轉 TensorRT INT8 引擎並量測 1080p 實機 FPS、延遲 (ms) 與功耗 (W)
chmod +x build_trt_int8_xavier.sh
bash build_trt_int8_xavier.sh edge_contextual_encoder_v5_int8qat_1080p.onnx
```
- **預期輸出**：產出 `*_xavier_int8.engine`、`*_xavier_trtexec.log`（含 Throughput FPS / median latency ms）與 `*_tegrastats.log`（含 VDD_IN 總功耗 W 與 RAM 佔用 MB）。
- **成功** → 將 log 傳回伺服器納入論文第四章「異質端雲實機部署實測表」。
- **失敗（若提示 `--workspace` 棄用）** → 將腳本內 `--workspace=2048` 改為 `--memPoolSize=workspace:2048MiB` 重跑即可。
