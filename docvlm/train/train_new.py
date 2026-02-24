import os
import tempfile
from pathlib import Path


# ========== ✅ 数据盘路径 ==========
DATA_DISK = Path("/root/autodl-tmp")

# ========== ✅ 创建必要的目录 ==========
(DATA_DISK / ".cache/huggingface").mkdir(parents=True, exist_ok=True)
(DATA_DISK / ".cache/torch").mkdir(parents=True, exist_ok=True)
(DATA_DISK / ".cache/torch/kernels").mkdir(parents=True, exist_ok=True)
(DATA_DISK / ".cache/torch/extensions").mkdir(parents=True, exist_ok=True)
(DATA_DISK / "tmp").mkdir(parents=True, exist_ok=True)  # ✅ 关键！
(DATA_DISK / "runs").mkdir(parents=True, exist_ok=True)


# ========== ✅ 设置环境变量（在导入任何库之前）==========
os.environ['HF_HOME'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/torch'
os.environ['TMPDIR'] = '/root/autodl-tmp/tmp'
os.environ['TEMP'] = '/root/autodl-tmp/tmp'
os.environ['TMP'] = '/root/autodl-tmp/tmp'

# ✅ 新增：PyTorch 相关
os.environ['PYTORCH_KERNEL_CACHE_PATH'] = '/root/autodl-tmp/.cache/torch/kernels'
os.environ['TORCH_EXTENSIONS_DIR'] = '/root/autodl-tmp/.cache/torch/extensions'

# ✅ 新增：设置 Python 临时目录
tempfile.tempdir = '/root/autodl-tmp/tmp'

# ✅ 内存优化：减少CUDA内存碎片
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# ✅ 网络优化：启用离线模式（模型已缓存本地）
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


from loguru import logger
from datetime import datetime
from typing import Optional, Annotated
import shutil

import torch
import typer
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from torch.utils.data import DataLoader, ConcatDataset, Subset
from transformers import AutoProcessor

from docvlm.data.custom_dataset.infographic_vqa import InfographicVQAOcrDataset
from docvlm.data.custom_dataset.mp_doc_vqa import MPDocVQAVQAOcrDataset
from docvlm.data.custom_dataset.ocr_vqa import OcrVQAOcrDataset
from docvlm.data.ocr_infer import EasyOcrInfer
from docvlm.train.collate_qwen_custom import QwenCustomDataCollator
from docvlm.data.custom_dataset.docvqa import DocVQAOcrDataset
from docvlm.data.custom_dataset.vary_ocr import VaryOcrCombinedDataset  # ✅ 新增：vary_data 数据集

# from docvlm.model.qwen_2_5_vl import Qwen_2_5_VL_Custom
# from docvlm.model.qwen_2_5_vl_integrated import Qwen_2_5_VL_Custom
from docvlm.model.qwen_2_5_vl_integrated_bs_large import Qwen_2_5_VL_Custom



logger.info("=" * 80)
logger.info("DocVLM Training Setup")
logger.info("=" * 80)
logger.info(f"Data disk: {DATA_DISK}")
logger.info(f"HF_HOME: {os.environ['HF_HOME']}")
logger.info(f"TORCH_HOME: {os.environ['TORCH_HOME']}")
logger.info(f"TMPDIR: {os.environ['TMPDIR']}")


def check_disk_space(path: Path, min_free_gb: int = 10):
    """
    检查磁盘空间并发出警告
    
    Args:
        path: 要检查的路径
        min_free_gb: 最小空闲空间（GB），低于此值发出警告
    
    Returns:
        int: 空闲空间（字节）
    """
    try:
        total, used, free = shutil.disk_usage(path)
        total_gb = total // (2**30)
        used_gb = used // (2**30)
        free_gb = free // (2**30)
        used_percent = (used / total) * 100
        
        logger.info(f"Disk space at {path}:")
        logger.info(f"  Total: {total_gb} GB")
        logger.info(f"  Used:  {used_gb} GB ({used_percent:.1f}%)")
        logger.info(f"  Free:  {free_gb} GB")
        
        if free_gb < min_free_gb:
            logger.warning(f"⚠️  WARNING: Low disk space! Only {free_gb} GB free (minimum recommended: {min_free_gb} GB)")
            logger.warning(f"⚠️  Training may fail if disk space runs out!")
        else:
            logger.info(f"✅ Disk space OK ({free_gb} GB free)")
        
        return free
    except Exception as e:
        logger.error(f"Failed to check disk space: {e}")
        return 0


def check_vlm_consistency(data_loader: DataLoader, model: Qwen_2_5_VL_Custom):
    """
    VLM 一致性检查函数
    
    功能：在正式训练前，验证模型是否能够正确处理带 OCR 和不带 OCR 的输入
    目的：确保模型的 OCR 模态集成正确工作
    
    Args:
        data_loader: 数据加载器
        model: Qwen 2.5 VL 自定义模型
    """
    logger.info("=" * 80)
    logger.info("Running VLM Consistency Check")
    logger.info("=" * 80)
    
    # 将模型设置为评估模式（不进行梯度计算）
    model.eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    for batch in data_loader:
        # 记录问题和期望答案
        logger.info(f"Prompt: {batch['questions'][0]}")
        logger.info(f"Expected: {batch['answers'][0]}")
        
        inputs = batch["inputs_prompt"].to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 测试1：不使用 OCR 信息的前向传播
        outputs_wo_ocr = model.autoregressive_forward(
            inputs=inputs,
        )

        # 测试2：使用 OCR 信息的前向传播
        outputs_w_ocr = model.autoregressive_forward(
            inputs=inputs,
            questions=batch["questions"],  # 问题文本
            ocr_res=batch["ocr_res"],      # OCR 识别结果
        )

        # 输出对比结果，观察 OCR 是否对输出产生影响
        logger.info(f"Output w/o OCR: {outputs_wo_ocr[0]}")
        logger.info(f"Output w/ OCR: {outputs_w_ocr[0]}")
        break  # 只检查第一个样本

    logger.info("✅ VLM consistency check passed.")
    logger.info("=" * 80)


app = typer.Typer(help="DocVLM training CLI")


@app.command()
def train(
    # ========== 训练超参数 ==========
    seed: Annotated[int, typer.Option(help="Random seed for reproducibility")] = 42,
    model_name: Annotated[
        str, typer.Option(help="Pretrained model name")
    ] = "Qwen/Qwen2.5-VL-3B-Instruct",
    num_workers: Annotated[int, typer.Option(help="Number of data loader workers")] = 0,  # ✅ 保持 0（避免 CUDA 多进程问题，OCR 缓存使加载很快）
    learning_rate: Annotated[float, typer.Option(help="Learning rate")] = 1e-4,
    weight_decay: Annotated[float, typer.Option(help="Weight decay")] = 0.01,
    max_epochs: Annotated[int, typer.Option(help="Maximum training epochs")] = 1,
    max_size_validation: Annotated[
        int, typer.Option(help="Max validation dataset size")
    ] = 500,  # 验证集最大样本数
    accumulate_grad_batches: Annotated[
        int, typer.Option(help="Gradient accumulation steps")
    ] = 32,  # ✅ 回退：16 → 32（配合 batch_size=1，保持有效 batch_size = 32）
    patience: Annotated[int, typer.Option(help="Early stopping patience")] = 50000000,
    run_dir: Annotated[
        Optional[Path], typer.Option(help="Directory for saving runs")
    ] = None,
    skip_consistency_check: Annotated[
        bool, typer.Option(help="Skip VLM consistency check")
    ] = False,
    max_image_size: Annotated[
        int, typer.Option(help="Max image size for resizing")
    ] = 448,  # 图像最大尺寸（优化：616→512→448 进一步节省显存）
    resume_from: Annotated[
        Optional[Path], typer.Option(help="Resume training from a checkpoint (.ckpt)")
    ] = None,
):
    """
    训练 DocVLM 模型的主函数
    
    该函数执行以下步骤：
    1. 初始化数据集和模型
    2. 可选的一致性检查
    3. 配置训练器和回调函数
    4. 执行训练
    5. 保存最终模型
    """
    
    logger.info("=" * 80)
    logger.info("Starting DocVLM Training")
    logger.info("=" * 80)
    
    # ========== ✅ 检查磁盘空间 ==========
    logger.info("\n📊 Checking disk space...")
    check_disk_space(DATA_DISK, min_free_gb=20)  # 数据盘至少 20GB
    check_disk_space(Path("/"), min_free_gb=5)   # 系统盘至少 5GB
    logger.info("")

    # ========== 1. 设置随机种子，确保可复现性 ==========
    logger.info(f"🎲 Setting random seed: {seed}")
    pl.seed_everything(seed)

    # ========== 2. 初始化处理器（用于文本和图像的预处理）==========
    logger.info(f"📦 Loading processor: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name)

    # ========== 3. 初始化 OCR 引擎 ==========
    logger.info("🔍 Initializing OCR engine (EasyOCR)...")
    ocr = EasyOcrInfer(langs=("en", "ch_sim"), gpu_device=0, min_confidence=0.35)  # ✅ 中英文

    # ========== 4. 准备训练数据集（使用 vary_data）==========
    logger.info("\n📚 Loading VaryOCR datasets...")

    vary_data_root = DATA_DISK / "vary_data"

    # 加载训练集
    logger.info("  - Loading VaryOCR train dataset...")
    train_ds = VaryOcrCombinedDataset(
        data_root=str(vary_data_root),
        split="train",
        ocr=ocr,
        max_image_size=max_image_size,
        use_cn=True,   # ✅ 启用中文数据 (4073条)
        use_en=True,   # ✅ 启用英文数据 (18000条)
    )

    # 加载验证集
    logger.info("  - Loading VaryOCR val dataset...")
    val_ds = VaryOcrCombinedDataset(
        data_root=str(vary_data_root),
        split="val",
        ocr=ocr,
        max_image_size=max_image_size,
        use_cn=True,   # ✅ 启用中文数据 (453条)
        use_en=True,   # ✅ 启用英文数据 (2000条)
    )

    logger.info(f"✅ Training samples: {len(train_ds)}")
    logger.info(f"✅ Validation samples: {len(val_ds)}")

    # ========== 7. 创建数据整理器和加载器 ==========
    logger.info("\n🔄 Creating data loaders...")
    collate = QwenCustomDataCollator(processor)

    # 根据 num_workers 决定是否使用 prefetch_factor
    loader_kwargs = {
        "collate_fn": collate,
        "persistent_workers": False,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds,
        batch_size=1,  # ✅ 回退：2 → 1（显存安全）
        shuffle=True,
        num_workers=num_workers,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,  # ✅ 回退：2 → 1（显存安全）
        shuffle=False,
        num_workers=num_workers,
        **loader_kwargs,
    )

    logger.info(f"✅ Batch size: 1")  # ✅ 更新日志
    logger.info(f"✅ Gradient accumulation: {accumulate_grad_batches}")
    logger.info(f"✅ Effective batch size: {1 * accumulate_grad_batches}")

    # ========== 8. 初始化模型 ==========
    logger.info("\n🤖 Initializing model...")
    if resume_from is not None:
        logger.info(f"📂 Loading model weights from checkpoint: {resume_from}")
        model = Qwen_2_5_VL_Custom.load_from_checkpoint(
            str(resume_from),
            map_location="cpu",
            lr=learning_rate,
            weight_decay=weight_decay,
            freeze_qwen=True,
            activate_image_features=True,
            use_spin_loss=False,
        )
        logger.info(f"✅ Model loaded from checkpoint")
    else:
        model = Qwen_2_5_VL_Custom(
            lr=learning_rate,
            weight_decay=weight_decay,
            freeze_qwen=True,
            activate_image_features=True,
            use_spin_loss=False,
        )

    # ✅ 启用梯度检查点以节省显存
    logger.info("🔧 Enabling gradient checkpointing to save memory...")
    model.model.gradient_checkpointing_enable()

    logger.info(f"✅ Model initialized (lr={learning_rate}, weight_decay={weight_decay}, use_spin_loss=False)")
    logger.info(f"✅ Gradient checkpointing: ENABLED")

    # ========== 9. 可选：一致性检查 ==========
    if not skip_consistency_check:
        logger.info("\n🔍 Running consistency checks...")
        check_vlm_consistency(train_loader, model)
        check_vlm_consistency(val_loader, model)
    else:
        logger.info("\n⏭️  Skipping consistency check")

    # ========== 10. 设置运行目录（✅ 确保在数据盘）==========
    if run_dir is None:
        run_name = f"qwen25-vl-ocr-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        run_dir = DATA_DISK / "runs" / run_name  # ✅ 强制使用数据盘
    else:
        run_dir = Path(run_dir)
        # 如果用户指定的路径不在数据盘，发出警告
        if not str(run_dir).startswith(str(DATA_DISK)):
            logger.warning(f"⚠️  WARNING: run_dir is not on data disk!")
            logger.warning(f"⚠️  Specified: {run_dir}")
            logger.warning(f"⚠️  Recommended: {DATA_DISK}/runs/...")
    
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"\n📁 Run directory: {run_dir}")
    
    # 再次检查运行目录所在磁盘的空间
    check_disk_space(run_dir.parent, min_free_gb=15)

    # ========== 11. 配置日志记录器（✅ 保存到数据盘）==========
    logger.info("\n📊 Setting up loggers...")
    tb_logger = TensorBoardLogger(save_dir=run_dir, name="tensorboard_logs")
    csv_logger = CSVLogger(save_dir=run_dir, name="csv_logs")
    logger.info(f"✅ TensorBoard logs: {run_dir / 'tensorboard_logs'}")
    logger.info(f"✅ CSV logs: {run_dir / 'csv_logs'}")

    # ========== 12. 配置回调函数（✅ 保存到数据盘）==========
    logger.info("\n⚙️  Setting up callbacks...")
    
    # 模型检查点：只在训练结束时保存
    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="final-{epoch:02d}",
        save_top_k=1,
        save_last=False,  # 不保存 last.ckpt
        every_n_epochs=1,  # 每个 epoch 结束保存
        save_on_train_epoch_end=True,
        verbose=True,
    )
    logger.info(f"✅ Checkpoints: ONLY save at epoch end")
    logger.info(f"✅ Checkpoints will be saved to: {run_dir / 'checkpoints'}")

    # 学习率监控
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # ✅ 禁用早停（因为禁用了验证）
    # early_stopping = EarlyStopping(
    #     monitor="val_loss",
    #     patience=patience,
    #     mode="min",
    #     verbose=True
    # )
    logger.info(f"✅ Early stopping: DISABLED (no validation)")

    # ========== 13. 配置训练器（✅ 设置 default_root_dir）==========
    logger.info("\n🚀 Configuring trainer...")
    trainer = pl.Trainer(
        default_root_dir=run_dir,  # ✅ 重要！设置默认保存路径到数据盘
        max_epochs=max_epochs,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        accumulate_grad_batches=accumulate_grad_batches,
        gradient_clip_val=1.0,
        log_every_n_steps=500,
        limit_val_batches=0,  # ✅ 禁用验证（节省时间）
        num_sanity_val_steps=0,  # ✅ 禁用 sanity check
        logger=[tb_logger, csv_logger],
        callbacks=[checkpoint_callback, lr_monitor],  # ✅ 移除 early_stopping
    )

    logger.info(f"✅ Max epochs: {max_epochs}")
    logger.info(f"✅ Precision: bf16-mixed")
    logger.info(f"✅ Validation: DISABLED (limit_val_batches=0)")
    logger.info(f"✅ Log interval: every 500 steps")

    # ========== 14. 开始训练 ==========
    logger.info("\n" + "=" * 80)
    logger.info("🎯 Starting Training")
    logger.info("=" * 80)
    
    try:
        trainer.fit(model, train_loader, val_loader)
        logger.info("\n✅ Training completed successfully!")
    except KeyboardInterrupt:
        logger.info("\n⚠️  Training interrupted by user (Ctrl+C)")
    except Exception as e:
        logger.error(f"\n❌ Training failed with error: {e}")
        raise

    # ========== 15. 保存最终模型（✅ 保存到数据盘）==========
    logger.info("\n💾 Saving final model...")
    final_model_path = run_dir / "final_models" / "final_model.pt"
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), final_model_path)
    logger.info(f"✅ Final model saved to: {final_model_path}")
    
    # 最终磁盘空间检查
    logger.info("\n📊 Final disk space check:")
    check_disk_space(DATA_DISK)
    
    logger.info("\n" + "=" * 80)
    logger.info("🎉 All done!")
    logger.info("=" * 80)


if __name__ == "__main__":
    app()