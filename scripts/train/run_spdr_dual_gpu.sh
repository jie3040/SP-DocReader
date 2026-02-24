#!/bin/bash

# SP-DR 训练启动脚本 - 双 GPU 优化版本
# 主模型在 GPU 0，参考模型在 GPU 1

echo "=========================================="
echo "SP-DR Training - Dual GPU Configuration"
echo "=========================================="
echo "Main model: GPU 0"
echo "Reference model: GPU 1"
echo "GFL Lambda: 0.3"
echo "=========================================="

# 检查 GPU 状态
echo "Checking GPU status..."
nvidia-smi

# 清理之前的训练进程
echo ""
echo "Cleaning up previous processes..."
pkill -f train_spdr

# 清理 GPU 缓存
echo "Clearing GPU cache..."
python3 -c "import torch; torch.cuda.empty_cache()"

# 等待一下
sleep 2

# 启动训练
echo ""
echo "Starting SP-DR training..."
cd /root/autodl-tmp/SP-DocReader

export PYTHONPATH=/root/autodl-tmp/SP-DocReader:$PYTHONPATH

python scripts/train/train_spdr_dual_gpu.py \
    2>&1 | tee /root/autodl-tmp/spdr_dual_gpu_training.log

echo ""
echo "Training completed or stopped."
echo "Log saved to: /root/autodl-tmp/spdr_dual_gpu_training.log"

