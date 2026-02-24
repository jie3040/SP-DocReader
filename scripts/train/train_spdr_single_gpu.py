#!/usr/bin/env python3
"""
使用 SP-DR (Self-Play Document Reader) 的训练脚本 - 单 GPU 版本
基于 SFT_3 检查点进行单个 epoch 的微调

优化策略：
- 单 GPU (48GB)，主模型和参考模型都在 GPU 0
- max_new_tokens = 768 (节省内存)
- batch_size = 1
- num_workers = 0
- 激进内存管理策略
"""

import os
import tempfile
from pathlib import Path

# ========== ✅ 数据盘路径 ==========
DATA_DISK = Path("/root/autodl-tmp")

# ========== ✅ 创建必要的目录 ==========
(DATA_DISK / ".cache/huggingface").mkdir(parents=True, exist_ok=True)
(DATA_DISK / ".cache/torch").mkdir(parents=True, exist_ok=True)
(DATA_DISK / "tmp").mkdir(parents=True, exist_ok=True)
(DATA_DISK / "runs").mkdir(parents=True, exist_ok=True)

# ========== ✅ 设置环境变量（在导入任何库之前）==========
os.environ['HF_HOME'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/torch'
os.environ['TMPDIR'] = '/root/autodl-tmp/tmp'
os.environ['TEMP'] = '/root/autodl-tmp/tmp'
os.environ['TMP'] = '/root/autodl-tmp/tmp'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from loguru import logger
from datetime import datetime
from typing import Optional
import shutil

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from docvlm.data.custom_dataset.vary_ocr import VaryOcrCombinedDataset
from docvlm.data.ocr_infer import EasyOcrInfer
from docvlm.train.collate_qwen_custom import QwenCustomDataCollator

# ✅ 导入包含OCR模块的完整模型
from docvlm.model.qwen_2_5_vl_integrated_bs_large import Qwen_2_5_VL_Custom

logger.info("=" * 80)
logger.info("DocVLM Training with SP-DR (Self-Play Document Reader) - Single GPU")
logger.info("=" * 80)
logger.info(f"Data disk: {DATA_DISK}")

# ========== 训练配置 ==========
SEED = 42
MODEL_NAME = "Qwen/Qwen3-VL-4B"
NUM_WORKERS = 0  # ✅ 最低配置
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
MAX_EPOCHS = 1  # 只训练 1 个 epoch
MAX_SIZE_VALIDATION = 500
ACCUMULATE_GRAD_BATCHES = 32
MAX_IMAGE_SIZE = 448
CHECKPOINT_PATH = "/root/autodl-tmp/final_model_SFT_3_Epoch.ckpt"

# ========== SP-DR 特定参数 ==========
SPDR_MIN_BETA = 0.1
SPDR_MAX_BETA = 0.5
SPDR_LOSS_TYPE = "sigmoid"  # 或 "relu"
SPDR_UPDATE_REF_EVERY_N_EPOCHS = 1
GFL_LAMBDA = 0.3  # Weight for GFL loss
MAX_NEW_TOKENS = 1024  # ✅ 修复内存泄漏后，可以使用更大的值

# ========== GPU 配置 ==========
MAIN_GPU = 0  # 单 GPU，所有模型都在 GPU 0

logger.info(f"Random seed: {SEED}")
pl.seed_everything(SEED)

logger.info(f"GPU Configuration:")
logger.info(f"  - Single GPU mode: GPU {MAIN_GPU}")
logger.info(f"  - Main model and reference model both on GPU {MAIN_GPU}")

# ========== 初始化处理器 ==========
logger.info(f"📦 Loading processor: {MODEL_NAME}")
processor = AutoProcessor.from_pretrained(MODEL_NAME)

# ========== 初始化 OCR 引擎 ==========
logger.info("🔍 Initializing OCR engine (EasyOCR)...")
ocr = EasyOcrInfer(langs=("en", "ch_sim"), gpu_device=MAIN_GPU, min_confidence=0.35)

# ========== 加载数据集 ==========
logger.info("\n📚 Loading VaryOCR datasets...")
vary_data_root = DATA_DISK / "vary_data"

logger.info("  - Loading VaryOCR train dataset...")
train_ds = VaryOcrCombinedDataset(
    data_root=str(vary_data_root),
    split="train",
    ocr=ocr,
    max_image_size=MAX_IMAGE_SIZE,
    use_cn=True,
    use_en=True,
)

logger.info("  - Loading VaryOCR val dataset...")
val_ds = VaryOcrCombinedDataset(
    data_root=str(vary_data_root),
    split="val",
    ocr=ocr,
    max_image_size=MAX_IMAGE_SIZE,
    use_cn=True,
    use_en=True,
)

# 限制验证集大小
if len(val_ds) > MAX_SIZE_VALIDATION:
    val_ds = torch.utils.data.Subset(val_ds, range(MAX_SIZE_VALIDATION))

logger.info(f"✅ Training samples: {len(train_ds)}")
logger.info(f"✅ Validation samples: {len(val_ds)}")

# ========== 创建数据加载器 ==========
logger.info("\n🔄 Creating data loaders...")
collate = QwenCustomDataCollator(processor)

loader_kwargs = {
    "batch_size": 1,  # ✅ 最低配置
    "collate_fn": collate,
    "num_workers": NUM_WORKERS,
    "pin_memory": True,
    "shuffle": True,
}

train_loader = DataLoader(train_ds, **loader_kwargs)
val_loader = DataLoader(val_ds, **{**loader_kwargs, "shuffle": False})

logger.info(f"✅ Train batches per epoch: {len(train_loader)}")
logger.info(f"✅ Val batches per epoch: {len(val_loader)}")

# ========== 初始化模型 ==========
logger.info("\n🤖 Initializing SP-DR model...")

# 创建新的 SP-DR 模型（启用 SP-DR loss）
logger.info("Creating new SP-DR model with OCR modules...")
model = Qwen_2_5_VL_Custom(
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    freeze_qwen=True,
    activate_image_features=True,
    use_spdr_loss=True,  # ✅ 启用 SP-DR loss
    gfl_lambda=GFL_LAMBDA,  # ✅ GFL loss 权重
    min_beta=SPDR_MIN_BETA,
    max_beta=SPDR_MAX_BETA,
    loss_type=SPDR_LOSS_TYPE,
    max_new_tokens=MAX_NEW_TOKENS,
    update_ref_model_every_n_epochs=SPDR_UPDATE_REF_EVERY_N_EPOCHS,
)

# 从 SFT_3 检查点加载权重（包括OCR模块和linear_layer）
logger.info(f"Loading weights from checkpoint: {CHECKPOINT_PATH}")
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

# 处理检查点中的 state_dict
if "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

# 加载权重（strict=False允许ref_model相关的键缺失）
missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

# 只记录非ref_model的缺失键
non_ref_missing = [k for k in missing_keys if not k.startswith("ref_model.")]
if non_ref_missing:
    logger.warning(f"Missing keys (non-ref): {non_ref_missing}")
if unexpected_keys:
    logger.warning(f"Unexpected keys: {unexpected_keys}")

# ========== 单 GPU 模式：参考模型也在 GPU 0 ==========
logger.info(f"\n🔧 Single GPU mode: reference model on GPU {MAIN_GPU}...")
if model.ref_model is not None:
    # 参考模型会自动在 GPU 0 上（因为 trainer devices=[0]）
    logger.info(f"✅ Reference model will be on GPU {MAIN_GPU} (same as main model)")
else:
    logger.warning("⚠️ Reference model is None!")

logger.info("✅ SP-DR model loaded successfully")
logger.info(f"   - min_beta: {SPDR_MIN_BETA}")
logger.info(f"   - max_beta: {SPDR_MAX_BETA}")
logger.info(f"   - gfl_lambda: {GFL_LAMBDA}")
logger.info(f"   - loss_type: {SPDR_LOSS_TYPE}")
logger.info(f"   - min_beta: {SPIN_MIN_BETA}")
logger.info(f"   - max_beta: {SPIN_MAX_BETA}")
logger.info(f"   - loss_type: {SPIN_LOSS_TYPE}")
logger.info(f"   - update_ref_every_n_epochs: {SPIN_UPDATE_REF_EVERY_N_EPOCHS}")
logger.info(f"   - max_new_tokens: {MAX_NEW_TOKENS}")

# ========== 配置训练器 ==========
logger.info("\n⚙️  Configuring trainer...")

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_dir = DATA_DISK / "runs" / f"spin_sft3_single_gpu_{timestamp}"
run_dir.mkdir(parents=True, exist_ok=True)

logger.info(f"Run directory: {run_dir}")

# 日志记录器
tb_logger = TensorBoardLogger(
    save_dir=str(run_dir / "logs"),
    name="tensorboard",
    version=0,
)

csv_logger = CSVLogger(
    save_dir=str(run_dir / "logs"),
    name="csv",
    version=0,
)

# 回调函数
checkpoint_callback = ModelCheckpoint(
    dirpath=str(run_dir / "checkpoints"),
    filename="epoch-{epoch:02d}-val_loss-{val_loss:.2f}",
    monitor="val_loss",
    mode="min",
    save_top_k=3,
    save_last=True,
    verbose=True,
)

lr_monitor = LearningRateMonitor(logging_interval="step")

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=50000000,  # 禁用早停
    verbose=True,
)

# 训练器配置 - 单 GPU
trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu",
    devices=[MAIN_GPU],  # ✅ 单 GPU
    logger=[tb_logger, csv_logger],
    callbacks=[checkpoint_callback, lr_monitor, early_stopping],
    accumulate_grad_batches=ACCUMULATE_GRAD_BATCHES,
    log_every_n_steps=10,
    check_val_every_n_epoch=1,
    enable_progress_bar=True,
    enable_model_summary=True,
)

# ========== 执行训练 ==========
logger.info("\n" + "=" * 80)
logger.info("🚀 Starting SPIN Training (Single GPU)")
logger.info("=" * 80)
logger.info("\n⚠️  Memory Management:")
logger.info("   - Aggressive memory cleanup enabled")
logger.info("   - Both models on same GPU (48GB)")
logger.info("   - Monitor with: nvidia-smi")
logger.info("")

try:
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )
    logger.info("\n" + "=" * 80)
    logger.info("✅ SPIN Training Completed Successfully!")
    logger.info("=" * 80)
except Exception as e:
    logger.error(f"❌ Training failed with error: {e}")
    import traceback
    logger.error(traceback.format_exc())
    raise

# ========== 保存最终模型 ==========
logger.info("\n💾 Saving final model...")
final_model_path = DATA_DISK / "final_model_SPIN_1_Epoch_768.ckpt"

# 在保存前将 ref_model 移回 CPU 以节省空间
if model.ref_model is not None:
    logger.info("Moving reference model to CPU before saving...")
    model.ref_model = model.ref_model.cpu()

trainer.save_checkpoint(final_model_path)
logger.info(f"✅ Final model saved to: {final_model_path}")

# ========== 生成训练报告 ==========
logger.info("\n" + "=" * 80)
logger.info("Training Report")
logger.info("=" * 80)
logger.info(f"Run directory: {run_dir}")
logger.info(f"Checkpoint path: {final_model_path}")
logger.info(f"Training duration: See logs in {run_dir}/logs")
logger.info("=" * 80)
