#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
PY=/opt/miniconda3/envs/py312/bin/python

echo "=== Starting Stage 1 (Feature Alignment Distillation, 10 epochs) at $(date) ==="
$PY -u train_asymmetric.py \
  --stage 1 \
  --dataset_dir /workspace/G/vimeo_90k/vimeo_septuplet \
  --pretrained_ckpt ./checkpoints/cvpr2025_video.pth.tar \
  --epochs 10 \
  --batch_size 8 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200 \
  --save_dir ./checkpoints/asymmetric

echo "=== Starting Stage 2 (End-to-End Rate-Distortion Fine-Tuning, 20 epochs) at $(date) ==="
$PY -u train_asymmetric.py \
  --stage 2 \
  --dataset_dir /workspace/G/vimeo_90k/vimeo_septuplet \
  --pretrained_ckpt ./checkpoints/cvpr2025_video.pth.tar \
  --resume ./checkpoints/asymmetric/asymmetric_stage1_best.pth \
  --epochs 20 \
  --batch_size 8 \
  --lr 1e-4 \
  --num_workers 4 \
  --use_thread_loader \
  --log_interval 200 \
  --save_dir ./checkpoints/asymmetric

echo "=== ALL TRAINING STAGES COMPLETED at $(date) ==="
