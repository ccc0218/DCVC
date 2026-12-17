#!/usr/bin/env bash
# ==============================================================================
# Jetson Xavier NX (eNVP-JNX-IV-V00008, 8GB, 21 TOPS INT8) TensorRT INT8 Builder
# ==============================================================================
# Run on Jetson Xavier NX (JetPack 5.x / TensorRT 8.x) after copying ONNX from server:
#   scp -P 222 root@140.118.107.177:/root/DCVC/DCVC-family/DCVC-RT/exports/Asymmetric_DCVC-RT_v.5.1/edge_contextual_encoder_v51_int8qat_1080p.onnx .
#   bash build_trt_int8_xavier.sh edge_contextual_encoder_v51_int8qat_1080p.onnx
set -euo pipefail

ONNX_FILE="${1:-edge_contextual_encoder_v5_int8qat_1080p.onnx}"
ENGINE_FILE="${ONNX_FILE%.onnx}_xavier_int8.engine"
LOG_FILE="${ONNX_FILE%.onnx}_xavier_trtexec.log"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

echo "=== [Xavier NX] Locking max performance mode (15W/20W + jetson_clocks) ==="
sudo nvpmodel -m 2 2>/dev/null || sudo nvpmodel -m 0 2>/dev/null || true
sudo jetson_clocks 2>/dev/null || true

echo "=== [Xavier NX] Building & Benchmarking TensorRT INT8/FP16 Engine ==="
echo "  ONNX  : ${ONNX_FILE}"
echo "  Engine: ${ENGINE_FILE}"

# Capture tegrastats power/memory in background during benchmark
tegrastats --interval 500 --logfile "${ONNX_FILE%.onnx}_tegrastats.log" &
TEGRA_PID=$!
trap "kill ${TEGRA_PID} 2>/dev/null || true" EXIT

${TRTEXEC} \
  --onnx="${ONNX_FILE}" \
  --int8 \
  --fp16 \
  --workspace=2048 \
  --avgRuns=100 \
  --warmUp=2000 \
  --dumpProfile \
  --saveEngine="${ENGINE_FILE}" 2>&1 | tee "${LOG_FILE}"

kill ${TEGRA_PID} 2>/dev/null || true
echo "=== [Xavier NX] DONE! Engine: ${ENGINE_FILE} | Log: ${LOG_FILE} ==="
grep -E "Throughput|Latency|median|mean" "${LOG_FILE}" | tail -n 10 || true
