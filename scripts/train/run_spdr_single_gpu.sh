#!/bin/bash

# SP-DR 训练启动脚本 - 单 GPU 版本
# 配置：max_new_tokens=1024, batch_size=1, num_workers=0

echo "========================================"
echo "SP-DR Training - Single GPU (48GB)"
echo "========================================"
echo "Configuration:"
echo "  - GPU: Single GPU (48GB)"
echo "  - max_new_tokens: 1024"
echo "  - batch_size: 1"
echo "  - num_workers: 0"
echo "  - gradient_accumulation: 32"
echo "  - gfl_lambda: 0.3"
echo "========================================"
echo ""

# 检查 GPU 状态
echo "Checking GPU status..."
nvidia-smi
echo ""

# 进入项目目录
cd /root/autodl-tmp/SP-DocReader

# 设置 Python 路径
export PYTHONPATH=/root/autodl-tmp/SP-DocReader:$PYTHONPATH

# 启动训练
echo "Starting SP-DR training..."
echo "Log file: /root/autodl-tmp/spdr_single_gpu_training.log"
echo ""

python scripts/train/train_spdr_single_gpu.py 2>&1 | tee /root/autodl-tmp/spdr_single_gpu_training.log

