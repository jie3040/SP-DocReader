from loguru import logger
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.utils import is_torchdynamo_compiling
from transformers import BatchFeature
import pytorch_lightning as L
import copy

from docvlm.modalities.ocr import OCRModule, OcrRes


class Qwen_2_5_VL_Custom(L.LightningModule):
    """
    自定义 Qwen 2.5 VL 模型，集成 OCR 模态 + Difference-Aware SPIN Loss
    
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
    - 使用 Difference-Aware SPIN Loss
    """

    def __init__(
        self,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        freeze_qwen: bool = True,
        activate_image_features: bool = True,
        # ========== SPIN Loss 相关参数 ==========
        use_spin_loss: bool = False,              # 是否使用 SPIN Loss
        min_beta: float = 0.1,                   # 初始温度
        max_beta: float = 0.5,                   # 最终温度
        loss_type: str = "sigmoid",              # Loss类型
        max_new_tokens: int = 128,               # 生成最大token数
        update_ref_model_every_n_epochs: int = 1, # Reference model更新频率
    ):
        super().__init__()
        # PyTorch Lightning 会自动保存这些超参数到 checkpoint
        self.save_hyperparameters()

        # Store hyperparameters as instance variables
        self.lr = lr
        self.weight_decay = weight_decay
        self.freeze_qwen = freeze_qwen
        self.activate_image_features = activate_image_features
        
        # SPIN Loss 参数
        self.use_spin_loss = use_spin_loss
        self.min_beta = min_beta
        self.max_beta = max_beta
        self.beta = min_beta
        self.loss_type = loss_type
        self.max_new_tokens = max_new_tokens
        self.update_ref_model_every_n_epochs = update_ref_model_every_n_epochs
        
        # 用于记录当前epoch
        self.current_epoch_num = 0

        # ========== 1. 加载预训练的 Qwen 2.5 VL 模型 ==========
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            trust_remote_code=True,
            torch_dtype="auto",
            device_map=None,
        )

        # 加载对应的处理器（用于推理时的解码）
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

        # ========== 2. 冻结 Qwen 基础模型（可选）==========
        if freeze_qwen:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

        # ========== 3. 新增 OCR 模块（可训练）==========
        self.ocr_module = OCRModule()
        self.linear_layer = torch.nn.Linear(
            self.ocr_module.encoder_dim,
            self.model.config.hidden_size,
            bias=False,
        )
        
        # 设置可训练参数
        for p in self.ocr_module.parameters():
            p.requires_grad = True
        for p in self.linear_layer.parameters():
            p.requires_grad = True

        # ========== 4. 初始化 Reference Model（用于 SPIN Loss）==========
        self.ref_model = None
        if self.use_spin_loss:
            self._init_ref_model()

    def _init_ref_model(self):
        """初始化reference model为当前model的副本"""
        logger.info("Initializing reference model for SPIN Loss...")
        self.ref_model = copy.deepcopy(self.model)
        # 冻结ref_model的所有参数
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        logger.info("Reference model initialized and frozen.")

    def _update_ref_model(self):
        """更新reference model为当前model的副本"""
        logger.info(f"Updating reference model at epoch {self.current_epoch_num}")
        # 删除旧的ref_model以释放内存
        if self.ref_model is not None:
            del self.ref_model
            torch.cuda.empty_cache()
        
        # 创建新的ref_model
        self.ref_model = copy.deepcopy(self.model)
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        logger.info("Reference model updated.")

    def concat_token_sequence(
        self, inputs: BatchFeature, ocr_features: Optional[torch.Tensor]
    ):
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
        """
        # 提取输入组件
        input_ids = inputs.get("input_ids", None)
        attention_mask = inputs.get("attention_mask", None)
        pixel_values = inputs.get("pixel_values", None)
        image_grid_thw = inputs.get("image_grid_thw", None)
        video_grid_thw = inputs.get("video_grid_thw", None)

        # 将所有张量移动到模型设备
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

        # 获取文本的词嵌入
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # 处理图像模态（如果存在）
        if pixel_values is not None and self.activate_image_features:
            image_embeds = self.model.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0)

            n_image_tokens = (input_ids == self.model.config.image_token_id).sum()
            n_image_features = image_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )

            mask = input_ids == self.model.config.image_token_id
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            image_mask = mask_expanded.to(inputs_embeds.device)

            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # 处理 OCR 模态（如果存在）
        if ocr_features is not None:
            ocr_embed = ocr_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = torch.cat([ocr_embed, inputs_embeds], dim=1)

            batch_size = inputs_embeds.shape[0]
            ocr_len = ocr_embed.shape[1]

            # 更新 input_ids
            ocr_token_ids = torch.full(
                (batch_size, ocr_len),
                fill_value=self.processor.tokenizer.pad_token_id,
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            input_ids = torch.cat([ocr_token_ids, input_ids], dim=1)

            # 更新 attention_mask
            ocr_attn = torch.ones(
                (batch_size, ocr_len),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([ocr_attn, attention_mask], dim=1)

            inputs_embeds = inputs_embeds.to(self.device, dtype=self.model.dtype)
        else:
            inputs_embeds = inputs_embeds.to(self.device, dtype=self.model.dtype)

        # 更新 inputs 字典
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
        """
        # 处理 OCR 特征
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            assert len(questions) == len(ocr_res) == 1, "Batch size must be 1"
            ocr_features = self.ocr_module.forward(questions[0], ocr_res[0])
            ocr_features = self.linear_layer(ocr_features)

        # 拼接所有模态的特征
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # 自回归生成
        with torch.no_grad():
            generated_ids = self.model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=inputs["attention_mask"],
                max_new_tokens=128,
                do_sample=False,
            )

        # 解码生成的 token IDs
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
        """
        # 处理 OCR 特征
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            assert len(questions) == len(ocr_res) == 1, "Batch size must be 1"
            ocr_features = self.ocr_module.forward(questions[0], ocr_res[0])
            ocr_features = self.linear_layer(ocr_features)

        # 拼接所有模态的特征
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # 调整标签以匹配 OCR 的添加
        if ocr_features is not None:
            ocr_len = ocr_features.shape[1]
            pad_ignore = torch.full(
                (labels.size(0), ocr_len),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([pad_ignore, labels], dim=1)

        # 通过 Qwen 模型计算输出和损失
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=inputs["attention_mask"],
            labels=labels,
        )
        
        return out

    # ========== SPIN Loss 相关方法 ==========
    
    @torch.no_grad()
    def generate_sequences(self, model, batch, ocr_features):
        """使用给定的模型生成序列（用于SPIN Loss）
        
        Args:
            model: 用于生成的模型（通常是ref_model）
            batch: 包含inputs, labels等的批次数据
            ocr_features: 已经处理好的OCR特征
            
        Returns:
            dict: 包含生成的input_ids, attention_mask, labels
        """
        model.eval()
        
        inputs = batch['inputs']
        labels = batch['labels']
        
        # 拼接OCR特征
        inputs_copy = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        inputs_updated, inputs_embeds = self.concat_token_sequence(inputs_copy, ocr_features)
        
        # 找到每个样本中label开始的位置（第一个不是-100的位置）
        # 注意：这里的labels已经包含了OCR部分的padding
        label_start_positions = []
        for i in range(labels.shape[0]):
            valid_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
            if len(valid_positions) > 0:
                label_start_positions.append(valid_positions[0].item())
            else:
                label_start_positions.append(inputs_updated["input_ids"].shape[1])
        
        # 生成序列（保留prompt部分，重新生成response）
        prompt_embeds_list = []
        prompt_attention_mask_list = []
        
        for i in range(inputs_embeds.shape[0]):
            start_pos = label_start_positions[i]
            prompt_embeds_list.append(inputs_embeds[i, :start_pos])
            prompt_attention_mask_list.append(inputs_updated["attention_mask"][i, :start_pos])
        
        # Padding到相同长度
        max_prompt_len = max(len(p) for p in prompt_embeds_list)
        
        prompt_embeds_padded = []
        prompt_attention_mask_padded = []
        for embeds, mask in zip(prompt_embeds_list, prompt_attention_mask_list):
            pad_len = max_prompt_len - len(embeds)
            if pad_len > 0:
                pad_embeds = torch.zeros(pad_len, embeds.shape[-1], device=embeds.device, dtype=embeds.dtype)
                embeds = torch.cat([embeds, pad_embeds], dim=0)
                mask = F.pad(mask, (0, pad_len), value=0)
            prompt_embeds_padded.append(embeds)
            prompt_attention_mask_padded.append(mask)
        
        prompt_embeds_padded = torch.stack(prompt_embeds_padded)
        prompt_attention_mask_padded = torch.stack(prompt_attention_mask_padded)
        
        # 生成新的response
        generated_ids = model.generate(
            inputs_embeds=prompt_embeds_padded,
            attention_mask=prompt_attention_mask_padded,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.model.config.pad_token_id,
            eos_token_id=self.model.config.eos_token_id,
        )
        
        # 构造生成的labels（将prompt部分mask为-100）
        generated_labels = generated_ids.clone()
        for i in range(generated_labels.shape[0]):
            # 注意：生成的序列长度可能与原始不同
            # 我们需要找到prompt结束的位置
            prompt_len = label_start_positions[i]
            # 由于生成时可能有padding，我们需要小心处理
            if prompt_len < generated_labels.shape[1]:
                generated_labels[i, :prompt_len] = -100
        
        # 构造attention_mask
        pad_token_id = self.model.config.pad_token_id if self.model.config.pad_token_id is not None else self.processor.tokenizer.pad_token_id
        generated_attention_mask = torch.ones_like(generated_ids, dtype=torch.long)
        if pad_token_id is not None:
            generated_attention_mask = generated_attention_mask.masked_fill(
                generated_ids == pad_token_id, 0
            )
        
        return {
            'input_ids': generated_ids,
            'attention_mask': generated_attention_mask,
            'labels': generated_labels,
        }

    @staticmethod
    def pad_to_same_length(tensor1, tensor2, pad_token_id):
        """将两个tensor padding到相同长度"""
        max_len = max(tensor1.shape[1], tensor2.shape[1])
        
        if tensor1.shape[1] < max_len:
            pad_size = max_len - tensor1.shape[1]
            tensor1 = F.pad(tensor1, (0, pad_size), value=pad_token_id)
        
        if tensor2.shape[1] < max_len:
            pad_size = max_len - tensor2.shape[1]
            tensor2 = F.pad(tensor2, (0, pad_size), value=pad_token_id)
        
        return tensor1, tensor2

    def make_masked_labels(self, labels, real_batch_size):
        """使用LCS算法mask掉真实标签和生成标签的公共子序列"""
        true_labels = labels[:real_batch_size].clone()
        pseudo_labels = labels[real_batch_size:].clone()

        def longest_common_subsequence(seq1, seq2):
            """计算最长公共子序列"""
            # 过滤掉-100
            seq1_filtered = [x for x in seq1 if x != -100]
            seq2_filtered = [x for x in seq2 if x != -100]
            
            if len(seq1_filtered) == 0 or len(seq2_filtered) == 0:
                return []
            
            dp = [[0] * (len(seq2_filtered) + 1) for _ in range(len(seq1_filtered) + 1)]

            for i in range(1, len(seq1_filtered) + 1):
                for j in range(1, len(seq2_filtered) + 1):
                    if seq1_filtered[i - 1] == seq2_filtered[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1] + 1
                    else:
                        dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

            # 反向查找LCS
            lcs = []
            i, j = len(seq1_filtered), len(seq2_filtered)

            while i > 0 and j > 0:
                if seq1_filtered[i - 1] == seq2_filtered[j - 1]:
                    lcs.append(seq1_filtered[i - 1])
                    i -= 1
                    j -= 1
                else:
                    if dp[i - 1][j] >= dp[i][j - 1]:
                        i -= 1
                    else:
                        j -= 1
            
            return lcs[::-1]

        # 逐行比较，找到LCS并mask
        for i in range(real_batch_size):
            true_label = true_labels[i].tolist()
            pseudo_label = pseudo_labels[i].tolist()

            lcs = longest_common_subsequence(true_label, pseudo_label)

            if len(lcs) == 0:
                continue

            # Mask伪标签中的LCS
            lcs_index = 0
            for j in range(len(pseudo_label)):
                if pseudo_label[j] == -100:
                    continue
                if lcs_index < len(lcs) and pseudo_label[j] == lcs[lcs_index]:
                    pseudo_labels[i][j] = -100
                    lcs_index += 1

            # Mask真实标签中的LCS
            lcs_index = 0
            for j in range(len(true_label)):
                if true_label[j] == -100:
                    continue
                if lcs_index < len(lcs) and true_label[j] == lcs[lcs_index]:
                    true_labels[i][j] = -100
                    lcs_index += 1

        final_labels = torch.cat((true_labels, pseudo_labels), dim=0)
        return final_labels

    def compute_log_probs(self, logits, labels):
        """计算给定logits在labels位置的log probabilities"""
        # Shift logits and labels
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # 计算log probabilities
        log_probs_all = F.log_softmax(shift_logits, dim=-1)
        
        # 选择正确标签的log probability
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # 创建gather用的index
        gather_index = shift_labels.unsqueeze(-1).clamp(min=0)
        
        # Gather log probs
        selected_log_probs = torch.gather(log_probs_all, dim=-1, index=gather_index).squeeze(-1)
        
        # Mask掉-100的位置
        mask = (shift_labels != -100).float()
        selected_log_probs = selected_log_probs * mask
        
        # 计算每个样本的平均log probability
        sum_log_probs = selected_log_probs.sum(dim=-1)
        count = mask.sum(dim=-1).clamp(min=1)
        avg_log_probs = sum_log_probs / count
        
        return avg_log_probs

    def spin_loss(
        self,
        policy_real_logps: torch.FloatTensor,
        policy_generated_logps: torch.FloatTensor,
        opponent_real_logps: torch.FloatTensor,
        opponent_generated_logps: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """计算SPIN loss"""
        
        real_rewards = policy_real_logps - policy_generated_logps.detach()
        generated_rewards = opponent_real_logps - opponent_generated_logps

        # 动态调整温度
        if self.trainer is not None and self.trainer.max_steps > 0:
            progress = self.global_step / self.trainer.max_steps
            self.beta = self.min_beta + progress * (self.max_beta - self.min_beta)
        
        # 计算loss
        if self.loss_type == "sigmoid":
            losses = -F.logsigmoid(self.beta * real_rewards)
            losses -= F.logsigmoid(-self.beta * generated_rewards)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return losses, real_rewards, generated_rewards

    def training_step(self, batch, batch_idx):
        """
        PyTorch Lightning 训练步骤
        支持标准SFT和SPIN Loss两种模式
        """
        
        if not self.use_spin_loss:
            # ========== 标准 SFT 训练 ==========
            out = self.forward(
                inputs=batch["inputs"],
                labels=batch["labels"],
                questions=batch["questions"],
                ocr_res=batch["ocr_res"],
            )
            
            self.log(
                "train_loss",
                out.loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
            return out.loss
        
        else:
            # ========== SPIN Loss 训练 ==========
            
            # 1. 处理OCR特征
            questions = batch["questions"]
            ocr_res = batch["ocr_res"]
            
            if ocr_res is None or questions is None:
                ocr_features = None
            else:
                assert len(questions) == len(ocr_res) == 1, "Batch size must be 1"
                ocr_features = self.ocr_module.forward(questions[0], ocr_res[0])
                ocr_features = self.linear_layer(ocr_features)
            
            real_batch_size = batch['inputs']['input_ids'].shape[0]
            
            # 2. 生成序列（使用ref_model）
            with torch.no_grad():
                generated_inputs = self.generate_sequences(self.ref_model, batch, ocr_features)
            

            # 3. 为原始输入构造inputs_embeds（包含OCR和图像特征）
            inputs_copy = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                          for k, v in batch['inputs'].items()}
            inputs_updated, real_inputs_embeds = self.concat_token_sequence(inputs_copy, ocr_features)
            
            # 调整labels以匹配OCR
            labels = batch['labels']
            if ocr_features is not None:
                ocr_len = ocr_features.shape[1]
                pad_ignore = torch.full(
                    (labels.size(0), ocr_len),
                    fill_value=-100,
                    dtype=labels.dtype,
                    device=labels.device,
                )
                labels = torch.cat([pad_ignore, labels], dim=1)
            
            # 4. 为生成的输入构造inputs_embeds（同样包含OCR和图像特征）
            # 注意：生成的序列不包含图像token，所以不需要处理图像特征
            # 只需要添加OCR特征
            

            generated_inputs_copy = {
                'input_ids': generated_inputs['input_ids'],
                'attention_mask': generated_inputs['attention_mask'],
                'pixel_values': None,  # ✅ 不处理图像
                'image_grid_thw': None,  # ✅ 不处理图像
            }
            generated_inputs_updated, generated_inputs_embeds = self.concat_token_sequence(
                generated_inputs_copy, ocr_features
            )
            
            # 5. Padding inputs_embeds到相同长度
            max_len = max(real_inputs_embeds.shape[1], generated_inputs_embeds.shape[1])
            
            # Pad real_inputs_embeds
            if real_inputs_embeds.shape[1] < max_len:
                pad_size = max_len - real_inputs_embeds.shape[1]
                pad_embeds = torch.zeros(
                    real_inputs_embeds.shape[0], pad_size, real_inputs_embeds.shape[2],
                    device=real_inputs_embeds.device, dtype=real_inputs_embeds.dtype
                )
                real_inputs_embeds = torch.cat([real_inputs_embeds, pad_embeds], dim=1)
            
            # Pad generated_inputs_embeds
            if generated_inputs_embeds.shape[1] < max_len:
                pad_size = max_len - generated_inputs_embeds.shape[1]
                pad_embeds = torch.zeros(
                    generated_inputs_embeds.shape[0], pad_size, generated_inputs_embeds.shape[2],
                    device=generated_inputs_embeds.device, dtype=generated_inputs_embeds.dtype
                )
                generated_inputs_embeds = torch.cat([generated_inputs_embeds, pad_embeds], dim=1)
            
            # Pad attention_mask和labels
            attention_mask_padded, generated_attention_mask_padded = self.pad_to_same_length(
                inputs_updated['attention_mask'], generated_inputs_updated['attention_mask'],
                pad_token_id=0
            )
            labels_padded, generated_labels_padded = self.pad_to_same_length(
                labels, generated_inputs['labels'],
                pad_token_id=-100
            )
            
            # 6. 合并batch (batch_size -> 2*batch_size)
            combined_inputs_embeds = torch.cat([real_inputs_embeds, generated_inputs_embeds], dim=0)
            combined_attention_mask = torch.cat([attention_mask_padded, generated_attention_mask_padded], dim=0)
            combined_labels = torch.cat([labels_padded, generated_labels_padded], dim=0)

            
            # 6. Forward pass (policy model)
            outputs = self.model(
                inputs_embeds=combined_inputs_embeds,
                attention_mask=combined_attention_mask,
            )
            logits = outputs.logits
            
            # 7. Forward pass (reference model)
            with torch.no_grad():
                ref_outputs = self.ref_model(
                    inputs_embeds=combined_inputs_embeds,
                    attention_mask=combined_attention_mask,
                )
                ref_logits = ref_outputs.logits
            
            # 8. 使用LCS构造masked labels
            masked_labels = self.make_masked_labels(combined_labels, real_batch_size)
            
            # 9. 计算log probabilities
            policy_log_probs = self.compute_log_probs(logits, masked_labels)
            opponent_log_probs = self.compute_log_probs(ref_logits, masked_labels)
            
            # 分离real和generated
            policy_real_probs = policy_log_probs[:real_batch_size]
            policy_generated_probs = policy_log_probs[real_batch_size:]
            opponent_real_probs = opponent_log_probs[:real_batch_size]
            opponent_generated_probs = opponent_log_probs[real_batch_size:]
            
            # 10. 计算Spin Loss
            loss, real_rewards, generated_rewards = self.spin_loss(
                policy_real_probs,
                policy_generated_probs,
                opponent_real_probs,
                opponent_generated_probs,
            )
            
            loss = loss.mean()
            
            # 11. 记录指标
            self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            self.log('beta', self.beta, prog_bar=True, on_step=True)
            self.log('real_rewards', real_rewards.mean(), on_step=True, on_epoch=True)
            self.log('generated_rewards', generated_rewards.mean(), on_step=True, on_epoch=True)
            self.log('policy_real_logps', policy_real_probs.mean(), on_step=True)
            self.log('policy_generated_logps', policy_generated_probs.mean(), on_step=True)
            
            # 计算mask比例
            mask_ratio = (masked_labels == -100).float().mean()
            self.log('mask_ratio', mask_ratio, on_step=True)
            
            return loss

    def validation_step(self, batch, batch_idx):
        """
        PyTorch Lightning 验证步骤
        """
        # 计算验证损失
        out = self.forward(
            inputs=batch["inputs"],
            labels=batch["labels"],
            questions=batch["questions"],
            ocr_res=batch["ocr_res"],
        )

        self.log(
            "val_loss",
            out.loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        
        # 生成样本进行质化评估
        if batch_idx == 0:
            with torch.no_grad():
                sample_output = self.autoregressive_forward(
                    inputs=batch["inputs_prompt"],
                    questions=batch["questions"],
                    ocr_res=batch["ocr_res"],
                )
                sample_text = f"Q: {batch['questions'][0]}\nA (pred): {sample_output[0]}\nA (true): {batch['answers'][0]}"
                logger.debug(
                    f"\nValidation sample (Epoch {self.current_epoch}):\n{sample_text}\n"
                )

    def on_train_epoch_end(self):
        """每个epoch结束时的回调"""
        self.current_epoch_num += 1
        
        # 每N个epoch更新一次reference model
        if self.use_spin_loss and self.current_epoch_num % self.update_ref_model_every_n_epochs == 0:
            self._update_ref_model()

    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        # 只优化可训练的参数
        params = list(self.ocr_module.parameters()) + list(
            self.linear_layer.parameters()
        )

        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=opt,
            mode="min",
            factor=0.5,
            patience=10,
            min_lr=1e-6,
        )

        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
