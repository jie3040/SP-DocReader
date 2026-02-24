import os
# 设置环境变量（在导入任何库之前）
os.environ['HF_HOME'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/torch'
os.environ['TMPDIR'] = '/root/autodl-tmp/tmp'
os.environ['TEMP'] = '/root/autodl-tmp/tmp'
os.environ['TMP'] = '/root/autodl-tmp/tmp'


from pathlib import Path
from loguru import logger
from datetime import datetime
from typing import Optional, Annotated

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

# from docvlm.model.qwen_2_5_vl import Qwen_2_5_VL_Custom
#from docvlm.model.qwen_2_5_vl_integrated import Qwen_2_5_VL_Custom
from docvlm.model.qwen_2_5_vl_integrated_bs_large import Qwen_2_5_VL_Custom

def check_vlm_consistency(data_loader: DataLoader, model: Qwen_2_5_VL_Custom):
    # Before training, just try a forward with & w/o OCR modality to be sure qwen model
    # is correctly requested

    """
    VLM 一致性检查函数
    
    功能：在正式训练前，验证模型是否能够正确处理带 OCR 和不带 OCR 的输入
    目的：确保模型的 OCR 模态集成正确工作
    
    Args:
        data_loader: 数据加载器
        model: Qwen 2.5 VL 自定义模型
    """
    

    # 将模型设置为评估模式（不进行梯度计算）
    model.eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    for batch in data_loader:
        # 记录问题和期望答案
        logger.info(f"Prompt: {batch['questions'][0]}\nExpected: {batch['answers'][0]}")
        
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
            questions=batch["questions"], # 问题文本
            ocr_res=batch["ocr_res"],  # OCR 识别结果
        )

        # 输出对比结果，观察 OCR 是否对输出产生影响
        logger.info(f"Output w/o OCR: {outputs_wo_ocr[0]}")
        logger.info(f"Output w/ OCR: {outputs_w_ocr[0]}")
        break # 只检查第一个样本

    logger.info("VLM consistency check passed.")


app = typer.Typer(help="DocVLM training CLI")


@app.command()
def train(
    # ========== 训练超参数 ==========
    seed: Annotated[int, typer.Option(help="Random seed for reproducibility")] = 42,
    model_name: Annotated[
        str, typer.Option(help="Pretrained model name")
    ] = "Qwen/Qwen2.5-VL-3B-Instruct",
    num_workers: Annotated[int, typer.Option(help="Number of data loader workers")] = 2,
    learning_rate: Annotated[float, typer.Option(help="Learning rate")] = 1e-4,
    weight_decay: Annotated[float, typer.Option(help="Weight decay")] = 0.01,
    max_epochs: Annotated[int, typer.Option(help="Maximum training epochs")] = 3,
    max_size_validation: Annotated[
        int, typer.Option(help="Max validation dataset size")
    ] = 400, # 验证集最大样本数
    accumulate_grad_batches: Annotated[
        int, typer.Option(help="Gradient accumulation steps")
    ] = 4, # 梯度累积步数（用于模拟更大的 batch size）
    patience: Annotated[int, typer.Option(help="Early stopping patience")] = 50000000,
    run_dir: Annotated[
        Optional[Path], typer.Option(help="Directory for saving runs")
    ] = None,
    skip_consistency_check: Annotated[
        bool, typer.Option(help="Skip VLM consistency check")
    ] = False,
    max_image_size: Annotated[
        int, typer.Option(help="Max image size for resizing")
    ] = 616, # 图像最大尺寸
):
    """Train the DocVLM model with OCR modality."""

    """
    训练 DocVLM 模型的主函数
    
    该函数执行以下步骤：
    1. 初始化数据集和模型
    2. 可选的一致性检查
    3. 配置训练器和回调函数
    4. 执行训练
    5. 保存最终模型
    """

    # ========== 1. 设置随机种子，确保可复现性 ==========
    pl.seed_everything(seed)

    # ========== 2. 初始化处理器（用于文本和图像的预处理）==========
    processor = AutoProcessor.from_pretrained(model_name)

    # ========== 3. 初始化 OCR 引擎 ==========
    # 使用 EasyOCR，支持英文，GPU 加速，最小置信度 0.35
    
    ocr = EasyOcrInfer(langs=("en",), gpu_device=0, min_confidence=0.35)

    # ========== 4. 准备训练数据集 ==========
    # DocVQA 数据集 - 文档视觉问答
    
    train_doc_vqa = DocVQAOcrDataset(
        split="train",
        ocr=ocr,
        train_ratio=0.05, # 95% 用于训练
        seed=seed,
        max_image_size=max_image_size,
    )
    val_doc_vqa = DocVQAOcrDataset(
        split="val",
        ocr=ocr,
        train_ratio=0.05,
        seed=seed,
        max_image_size=max_image_size,
    )

    # InfographicVQA 数据集 - 信息图视觉问答
    train_infographic_vqa = InfographicVQAOcrDataset(
        split="train",
        ocr=ocr,
        train_ratio=0.05,
        seed=seed,
        max_image_size=max_image_size,
    )
    val_infographic_vqa = InfographicVQAOcrDataset(
        split="val",
        ocr=ocr,
        train_ratio=0.05,
        seed=seed,
        max_image_size=max_image_size,
    )

    # OcrVQA 数据集 - OCR 视觉问答
    train_ocr_vqa = OcrVQAOcrDataset(
        split="train", ocr=ocr, seed=seed, max_image_size=max_image_size
    )
    val_ocr_vqa = OcrVQAOcrDataset(
        split="validation", ocr=ocr, seed=seed, max_image_size=max_image_size
    )

    # MPDocVQA 数据集 - 多页文档视觉问答
    val_mp_doc_vqa = MPDocVQAVQAOcrDataset(
        split="val", ocr=ocr, seed=seed, max_image_size=max_image_size
    )

    # ========== 5. 合并数据集 ==========
    # 训练集：合并三个不同的训练数据集
    train_datasets = [train_doc_vqa,train_infographic_vqa,train_ocr_vqa]

    # 验证集：包含四个不同的验证数据集
    validation_datasets = [
        val_doc_vqa,val_infographic_vqa,val_ocr_vqa,val_mp_doc_vqa
    ]

    # ========== 6. 限制验证集大小 ==========
    # 将最大验证样本数平均分配到各个验证数据集
    size_per_dataset = max_size_validation // len(validation_datasets)
    concatenated_val_datasets = []
    for i in range(len(validation_datasets)):
        # 每个数据集只取前 size_per_dataset 个样本
        concatenated_val_datasets.append(
            Subset(validation_datasets[i], range(size_per_dataset))
        )

    # 创建最终的训练集和验证集
    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(concatenated_val_datasets)

    logger.info(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")

    # ========== 7. 创建数据整理器和加载器 ==========
    collate = QwenCustomDataCollator(processor)

    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        persistent_workers=False,
    )

    # ========== 8. 初始化模型 ==========
    model = Qwen_2_5_VL_Custom(
        lr=learning_rate,
        weight_decay=weight_decay,
        freeze_qwen=True,
        activate_image_features=True,
    )

    # ========== 9. 可选：一致性检查 ==========
    if not skip_consistency_check:
        check_vlm_consistency(train_loader, model)
        check_vlm_consistency(val_loader, model)

    # ========== 10. 设置运行目录 ==========
    if run_dir is None:
        run_name = f"qwen25-vl-ocr-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        run_dir = Path("runs") / run_name

    # ========== 11. 配置日志记录器 ==========
    tb_logger = TensorBoardLogger(save_dir=run_dir, name="tensorboard_logs")
    csv_logger = CSVLogger(save_dir=run_dir, name="csv_logs")

    # ========== 12. 配置回调函数 ==========
    # 模型检查点：保存最佳模型
    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="{epoch:02d}-{step:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        every_n_train_steps=500,
    )

    # 学习率监控
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # 早停：如果验证损失不再改善则停止训练
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=patience, mode="min", verbose=True
    )

    # ========== 13. 配置训练器 ==========
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true", # 混合精度训练
        accumulate_grad_batches=accumulate_grad_batches, # 梯度累积
        gradient_clip_val=1.0, # 梯度裁剪，防止梯度爆炸
        log_every_n_steps=50, # 每 10 步记录一次日志
        val_check_interval=5,  # Check validation every 500 steps # 每 500 步进行一次验证
        logger=[tb_logger, csv_logger],
        callbacks=[checkpoint_callback, lr_monitor, early_stopping],
        num_sanity_val_steps=2,  # Validate a few batches before training # 训练前先验证 2 个 batch（健全性检查）
    )
    # ========== 14. 开始训练 ==========
    trainer.fit(model, train_loader, val_loader)

    # ========== 15. 保存最终模型 ==========
    final_model_path = run_dir / "final_models" / "final_model.pt"
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), final_model_path)
    logger.info(f"Final model saved to {final_model_path}")


if __name__ == "__main__":
    app()
