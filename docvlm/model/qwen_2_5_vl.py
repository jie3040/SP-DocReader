from loguru import logger
from typing import List, Optional

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.utils import is_torchdynamo_compiling
from transformers import BatchFeature
import pytorch_lightning as L

from docvlm.modalities.ocr import OCRModule, OcrRes


class Qwen_2_5_VL_Custom(L.LightningModule):


    """
    自定义 Qwen 2.5 VL 模型，集成 OCR 模态
    
    架构概述：
    ┌──────────────────────────────────────────────────────────┐
    │                  Qwen 2.5 VL 基础模型                     │
    │              (冻结，不更新参数)                           │
    │  - Vision Encoder: 处理图像                              │
    │  - Language Model: 生成文本                              │
    └──────────────────────────────────────────────────────────┘
                            ↓
    ┌──────────────────────────────────────────────────────────┐
    │              新增的可训练模块                             │
    │  1. OCR Module: 编码 OCR 文本                            │
    │  2. Linear Layer: 将 OCR 特征投影到模型维度              │
    └──────────────────────────────────────────────────────────┘
    
    训练策略：
    - 冻结 Qwen 基础模型（freeze_qwen=True）
    - 只训练 OCR 模块和投影层
    - 这是一种参数高效的微调方法（类似 Adapter）
    """
    

    def __init__(
        self,
        lr: float = 1e-4,     # 学习率
        weight_decay: float = 0.01,    # 权重衰减（L2 正则化）
        freeze_qwen: bool = True,       # 是否冻结 Qwen 基础模型
        activate_image_features: bool = True,  # 是否使用图像特征
    ):
        super().__init__()
        # PyTorch Lightning 会自动保存这些超参数到 checkpoint
        self.save_hyperparameters()

        # Store hyperparameters as instance variables
        # 保存超参数为实例变量
        self.lr = lr
        self.weight_decay = weight_decay
        self.freeze_qwen = freeze_qwen
        self.activate_image_features = activate_image_features

        # ========== 1. 加载预训练的 Qwen 2.5 VL 模型 ==========
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            trust_remote_code=True,      # 允许执行远程代码
            torch_dtype="auto",          # 自动选择数据类型（通常是 float16）
            device_map=None,  # Lightning moves module to the right device  # Lightning 会自动处理设备分配
        )

        # 加载对应的处理器（用于推理时的解码）
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

        # ========== 2. 冻结 Qwen 基础模型（可选）==========
        if freeze_qwen:
            for p in self.model.parameters():
                p.requires_grad = False

            # 设置为评估模式（禁用 dropout 等）
            self.model.eval()

        # ========== 3. 新增 OCR 模块（可训练）==========
        # OCRModule: 使用 T5 编码器处理 OCR 文本
        self.ocr_module = OCRModule()

        # 线性投影层：将 OCR 特征维度对齐到 Qwen 的隐藏层维度
        self.linear_layer = torch.nn.Linear(
            self.ocr_module.encoder_dim,  # The OCR embedding dimension after T5 encoder
            self.model.config.hidden_size,  # The hidden size of Qwen2.5-VL model
            bias=False,
        )
        
        # trainable path
        # ========== 4. 设置可训练参数 ==========
        # OCR 模块的所有参数都是可训练的
        for p in self.ocr_module.parameters():
            p.requires_grad = True
        # 线性层的参数也是可训练的
        for p in self.linear_layer.parameters():
            p.requires_grad = True

        self.activate_image_features = activate_image_features

    def concat_token_sequence(
        self, inputs: BatchFeature, ocr_features: Optional[torch.Tensor]
    ):
        """
        In this method, we concatenate the OCR embeddings to the input embeddings.
        """
        """
        拼接 token 序列：将 OCR 特征添加到输入嵌入中
        
        工作流程：
        1. 获取文本的词嵌入（text embeddings）
        2. 如果有图像，用图像特征替换图像 token 的嵌入
        3. 如果有 OCR，在序列开头拼接 OCR 特征
        
        序列结构变化：
        原始: [text_tokens] [image_tokens] [more_text]
              ↓ (替换图像 token)
        中间: [text_embeds] [image_features] [more_text_embeds]
              ↓ (拼接 OCR)
        最终: [ocr_features] [text_embeds] [image_features] [more_text_embeds]
        
        Args:
            inputs: BatchFeature，包含 input_ids, attention_mask, pixel_values 等
            ocr_features: OCR 特征张量 (batch_size, ocr_seq_len, hidden_size)
            
        Returns:
            tuple: (更新后的 inputs, inputs_embeds)
        """

        
        # In input_ids, we have the text tokens and image tokens.
        # The input_embeddings are the embeddings of these tokens.
        # But it miss the image features and OCR embeddings.

         # ========== 提取输入组件 ==========
        input_ids = inputs.get("input_ids", None)
        attention_mask = inputs.get("attention_mask", None)
        pixel_values = inputs.get("pixel_values", None)
        image_grid_thw = inputs.get("image_grid_thw", None)  # 图像网格布局 (时间/高/宽)
        video_grid_thw = inputs.get("video_grid_thw", None)  # Unused in this case

        # Move to device
        # ========== 将所有张量移动到模型设备 ==========
        for k in (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "video_grid_thw",
        ):
            if inputs.get(k, None) is not None:
                inputs[k] = inputs[k].to(self.model.device)
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]

        # ========== 1. 获取文本的词嵌入 ==========
        # 将 token IDs 转换为词向量
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # ========== 2. 处理图像模态（如果存在）==========
        if (
            pixel_values is not None and self.activate_image_features
        ):  # Add Image modality
            # FROM QWEN2.5-VL code:
            # Here we build the image features from the pixel values.
            # And we replace the image tokens in the input embeddings with these image features.
            # 添加图像模态
            # 来自 QWEN2.5-VL 官方代码的逻辑：
            # 从像素值构建图像特征
            # 然后用这些图像特征替换输入嵌入中的图像 token

            # 提取图像特征
            image_embeds = self.model.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0)  # 合并所有图像特征

            # 验证图像 token 数量与图像特征数量匹配
            n_image_tokens = (input_ids == self.model.config.image_token_id).sum()
            
            n_image_features = image_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )

            # 创建掩码：标记哪些位置是图像 token
            mask = input_ids == self.model.config.image_token_id
            mask_unsqueezed = mask.unsqueeze(-1) # (batch, seq_len, 1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)  # (batch, seq_len, hidden)
            image_mask = mask_expanded.to(inputs_embeds.device)

            # 将图像特征移动到正确的设备和数据类型
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

            # 用图像特征替换图像 token 的嵌入
            # masked_scatter: 在 mask 为 True 的位置，用 image_embeds 替换
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # ========== 3. 处理 OCR 模态（如果存在）==========
        if ocr_features is not None:  # Add OCR modality
            # from me
            # Here we will concatenate the OCR embeddings to the input embeddings.

            # 自定义的 OCR 集成逻辑
            # 将 OCR 嵌入拼接到输入嵌入的开头
            
            ocr_embed = ocr_features.to(inputs_embeds.device, inputs_embeds.dtype)
            # It's probably a wrong idea to add ocr embed at the beginning, but whatever 

            # 注释：在开头添加 OCR 可能不是最优方案，但先这样实现
            # 更好的做法可能是根据 OCR 文本的空间位置插入
            inputs_embeds = torch.cat([ocr_embed, inputs_embeds], dim=1)
           

            batch_size = inputs_embeds.shape[0]
            ocr_len = ocr_embed.shape[1]  # OCR 序列长度

            # Update input_ids size (we add 0 as the new token for OCR)
            # Note: In reality, i don't think the input_ids are actually used for the rest of the model
            # but if we don't update the size of input_ids, the model will complain
            # about the size mismatch between input_ids and inputs_embeds.

            # ========== 更新 input_ids 的大小 ==========
            # 注意：实际上 input_ids 在后续可能不会被使用
            # 但如果不更新大小，模型会报错（维度不匹配）
            # 所以我们为 OCR token 创建占位符（使用 pad_token_id）
            
            ocr_token_ids = torch.full(
                (batch_size, ocr_len),
                fill_value=self.processor.tokenizer.pad_token_id,  # Use pad_token_id
                dtype=input_ids.dtype,
                device=input_ids.device,
            )

            # 在开头拼接 OCR token IDs
            input_ids = torch.cat([ocr_token_ids, input_ids], dim=1)

            # Update attention mask to account for OCR embeddings
            # ========== 更新 attention_mask ==========
            # 为 OCR 嵌入创建全 1 的注意力掩码（表示这些位置都是有效的）
            ocr_attn = torch.ones(
                (batch_size, ocr_len),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )

            # 拼接到原始 attention_mask 前面
            attention_mask = torch.cat([ocr_attn, attention_mask], dim=1)

            # 移动到正确的设备和数据类型
            inputs_embeds = inputs_embeds.to(self.device, dtype=self.model.dtype)
        else:
            inputs_embeds = inputs_embeds.to(self.device, dtype=self.model.dtype)

        # Update inputs with the new input_ids and attention_mask
        # ========== 更新 inputs 字典 ==========
        
        inputs["input_ids"] = input_ids
        inputs["attention_mask"] = attention_mask
        
        return inputs, inputs_embeds

    def autoregressive_forward(
        self,
        inputs: BatchFeature,
        questions: Optional[List[str]] = None,
        ocr_res: Optional[List[OcrRes]] = None,
    ):

        """
        自回归生成（推理模式）
        
        用途：
        - 一致性检查时使用
        - 验证时生成样本输出
        - 实际推理时使用
        
        与 forward() 的区别：
        - forward(): 训练模式，需要 labels，计算损失
        - autoregressive_forward(): 推理模式，生成文本
        
        Args:
            inputs: 输入的 BatchFeature
            questions: 问题列表（用于 OCR 模块）
            ocr_res: OCR 结果列表
            
        Returns:
            list[str]: 生成的文本列表
        """

        # ========== 处理 OCR 特征 ==========
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            # 当前只支持 batch_size=1
            assert len(questions) == len(ocr_res) == 1, "Batch size must be 1"

            # 通过 OCR 模块编码 OCR 结果
            ocr_features = self.ocr_module.forward(questions[0], ocr_res[0])

            # 投影到 Qwen 的隐藏层维度
            ocr_features = self.linear_layer(
                ocr_features
            )  # Project OCR features to the model's hidden size

        # ========== 拼接所有模态的特征 ==========
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # ========== 自回归生成 ==========
        # 使用 torch.no_grad() 因为这是推理，不需要计算梯度
        with torch.no_grad():
            generated_ids = self.model.generate(
                inputs_embeds=inputs_embeds,  # 直接传入嵌入（而非 input_ids）
                attention_mask=inputs["attention_mask"],
                max_new_tokens=128,  # limit for the answer
                do_sample=False,  # greedy decoding; or True with temperature for randomness  # 贪婪解码（确定性输出）
            )   # do_sample=True 可以启用采样（带温度的随机性）

        # ========== 解码生成的 token IDs ==========
        decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return decoded

    def forward(
        self,
        inputs: BatchFeature,
        labels: torch.Tensor,
        questions: Optional[List[str]] = None,
        ocr_res: Optional[List[OcrRes]] = None,
    ):

        """
        前向传播（训练模式）
        
        这是核心的训练逻辑！
        
        工作流程：
        1. 编码 OCR 特征
        2. 拼接所有模态（文本、图像、OCR）
        3. 调整标签以匹配新的序列长度
        4. 通过 Qwen 模型计算损失
        
        Args:
            inputs: BatchFeature，包含 input_ids, pixel_values 等
            labels: 标签张量（已在 collator 中掩码）
            questions: 问题列表
            ocr_res: OCR 结果列表
            
        Returns:
            ModelOutput: 包含 loss 和 logits
        """
        
        # in inputs, there is input_ids, attention_mask, pixel_values, and image_grid_thw
        # input_ids is the tokenized text input with image tokens
        # attention_mask is the mask for the input_ids
        # pixel_values is the image features extracted from the image
        # image_grid_thw is the grid layout for the image features

        # inputs 包含:
        # - input_ids: 带图像 token 的文本 token IDs
        # - attention_mask: input_ids 的掩码
        # - pixel_values: 从图像提取的图像特征
        # - image_grid_thw: 图像特征的网格布局

        # ========== 1. 处理 OCR 特征 ==========
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            assert len(questions) == len(ocr_res) == 1, "Batch size must be 1"
            
            # 通过 OCR 模块编码
            ocr_features = self.ocr_module.forward(questions[0], ocr_res[0])

            # 投影到模型的隐藏层维度
            ocr_features = self.linear_layer(
                ocr_features
            )  # Project OCR features to the model's hidden size

        # ========== 2. 拼接所有模态的特征 ==========
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # ========== 3. 调整标签以匹配 OCR 的添加 ==========
        if ocr_features is not None:
            # If OCR modality has been concatenated, we need to prepend -100 to labels for the same number of OCR tokens

            # 如果拼接了 OCR 模态，需要在标签前面也添加相应数量的 -100
            # 因为 OCR 特征被添加到了序列开头
            
            ocr_len = ocr_features.shape[1]  # OCR 序列长度

            # 创建全 -100 的填充（表示忽略这部分的损失）
            pad_ignore = torch.full(
                (labels.size(0), ocr_len),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            
            # 在标签前面拼接
            labels = torch.cat([pad_ignore, labels], dim=1)

            # 结果：
            # 原始 labels: [-100, -100, -100, 104, 105, 106, -100]
            # 新 labels:   [-100(OCR), -100(OCR), -100, -100, -100, 104, 105, 106, -100]
            #              ← OCR 忽略 → ← 提示忽略 → ← 答案计算损失 → ← 填充忽略 →
            

        # ========== 4. 通过 Qwen 模型计算输出和损失 ==========
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=inputs["attention_mask"],
            labels=labels,
        )

        # out 包含:
        # - out.loss: 自动计算的交叉熵损失（只在非 -100 位置）
        # - out.logits: 模型的输出 logits
        
        return out

    def training_step(self, batch, batch_idx):

        """
        PyTorch Lightning 训练步骤
        
        这个方法会在每个训练批次时被自动调用
        
        Args:
            batch: 从 DataLoader 获取的批次数据
            batch_idx: 批次索引
            
        Returns:
            torch.Tensor: 损失值（Lightning 会自动反向传播）
        """

        # ========== 前向传播，计算损失 ==========
        out = self.forward(
            inputs=batch["inputs"],   # BatchFeature
            labels=batch["labels"],   # 带掩码的标签
            questions=batch["questions"],  # 问题文本
            ocr_res=batch["ocr_res"],      # OCR 结果
        ) 

        # ========== 记录损失到日志 ==========
        self.log(
            "train_loss",
            out.loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        return out.loss

    def validation_step(self, batch, batch_idx):

        """
        PyTorch Lightning 验证步骤
        
        验证时做两件事：
        1. 计算验证损失（量化评估）
        2. 生成样本输出（质化评估）
        
        Args:
            batch: 验证批次
            batch_idx: 批次索引
        """

        # ========== 1. 计算验证损失 ==========
        out = self.forward(
            inputs=batch["inputs"],
            labels=batch["labels"],
            questions=batch["questions"],
            ocr_res=batch["ocr_res"],
        )

        # 记录验证损失
        self.log(
            "val_loss",
            out.loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Generate sample output occasionally for qualitative evaluation

        # ========== 2. 偶尔生成样本进行质化评估 ==========
        # 只在第一个批次生成，避免拖慢验证速度
        
        if batch_idx == 0:  # Only for the first batch to avoid slowing validation
            with torch.no_grad():
                # 使用推理模式生成答案
                sample_output = self.autoregressive_forward(
                    inputs=batch["inputs_prompt"],
                    questions=batch["questions"],
                    ocr_res=batch["ocr_res"],
                )
                # Log sample as a string for manual inspection
                # 格式化输出用于手动检查
                sample_text = f"Q: {batch['questions'][0]}\nA (pred): {sample_output[0]}\nA (true): {batch['answers'][0]}"
                logger.debug(
                    f"\nValidation sample (Epoch {self.current_epoch}):\n{sample_text}\n"
                )

    def configure_optimizers(self):
        """
        配置优化器和学习率调度器
        
        优化策略：
        - 优化器: AdamW（带权重衰减的 Adam）
        - 调度器: ReduceLROnPlateau（验证损失不降时减小学习率）
        
        Returns:
            dict: 包含优化器和调度器配置
        """

        # ========== 只优化可训练的参数 ==========
        # OCR 模块 + 线性投影层
        # Qwen 基础模型的参数被冻结，不在这里
        params = list(self.ocr_module.parameters()) + list(
            self.linear_layer.parameters()
        )

        # ========== 创建 AdamW 优化器 ==========
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)

        # ========== 创建学习率调度器 ==========
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=opt,
            mode="min",   # 监控指标越小越好
            factor=0.5,   # 学习率衰减因子（减半）
            patience=10,  # 容忍 10 个 epoch 没有改善
            min_lr=1e-6,  # 最小学习率
        )

        # ========== 返回配置字典 ==========
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
