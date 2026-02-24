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
from docvlm.train.spdr_loss import compute_rdm_loss, compute_gfl_loss


class Qwen_2_5_VL_Custom(L.LightningModule):
    """
    自定义 Qwen 3 VL 模型，集成 OCR 模态 + SP-DR Loss (RDM + GFL)

    ✅ 支持 batch_size > 1
    """

    def __init__(
        self,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        freeze_qwen: bool = True,
        activate_image_features: bool = True,
        # ========== SP-DR Loss 相关参数 ==========
        use_spdr_loss: bool = False,
        gfl_lambda: float = 0.3,  # Weight for GFL loss
        min_beta: float = 0.1,
        max_beta: float = 0.5,
        loss_type: str = "sigmoid",
        max_new_tokens: int = 768,  # ✅ 降低到 768 以减少内存使用（从 1024）
        update_ref_model_every_n_epochs: int = 1,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Store hyperparameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.freeze_qwen = freeze_qwen
        self.activate_image_features = activate_image_features

        # SP-DR Loss 参数
        self.use_spdr_loss = use_spdr_loss
        self.gfl_lambda = gfl_lambda
        self.min_beta = min_beta
        self.max_beta = max_beta
        self.beta = min_beta
        self.loss_type = loss_type
        self.max_new_tokens = max_new_tokens
        self.update_ref_model_every_n_epochs = update_ref_model_every_n_epochs

        self.current_epoch_num = 0

        # ========== 加载模型 ==========
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen3-VL-4B",
            trust_remote_code=True,
            torch_dtype="auto",
            device_map=None,
        )
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B")

        # ========== 冻结 Qwen ==========
        if freeze_qwen:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

        # ========== OCR 模块 ==========
        self.ocr_module = OCRModule()
        self.linear_layer = torch.nn.Linear(
            self.ocr_module.encoder_dim,
            self.model.config.hidden_size,
            bias=False,
        )
        
        for p in self.ocr_module.parameters():
            p.requires_grad = True
        for p in self.linear_layer.parameters():
            p.requires_grad = True

        # ========== Reference Model ==========
        self.ref_model = None
        if self.use_spdr_loss:
            self._init_ref_model()

    def _init_ref_model(self):
        """初始化reference model"""
        logger.info("Initializing reference model for SP-DR Loss...")
        self.ref_model = copy.deepcopy(self.model)
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        logger.info("Reference model initialized and frozen.")

    def _update_ref_model(self):
        """更新reference model"""
        logger.info(f"Updating reference model at epoch {self.current_epoch_num}")
        if self.ref_model is not None:
            del self.ref_model
            torch.cuda.empty_cache()

        self.ref_model = copy.deepcopy(self.model)
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        logger.info("Reference model updated.")

    # ========== ✅ 修改1: 支持批处理的 OCR 特征提取 ==========
    def process_ocr_features_batch(
        self, 
        questions: List[str], 
        ocr_res: List[OcrRes]
    ) -> torch.Tensor:
        """
        批量处理 OCR 特征
        
        Args:
            questions: 问题列表 (batch_size,)
            ocr_res: OCR 结果列表 (batch_size,)
            
        Returns:
            torch.Tensor: OCR 特征 (batch_size, M=64, hidden_size)
        """
        batch_size = len(questions)
        assert len(ocr_res) == batch_size, "questions and ocr_res must have same length"
        
        ocr_features_list = []
        for i in range(batch_size):
            # 处理每个样本
            ocr_feat = self.ocr_module.forward(questions[i], ocr_res[i])
            # shape: (1, 64, 768)
            ocr_feat = self.linear_layer(ocr_feat)
            # shape: (1, 64, hidden_size)
            ocr_features_list.append(ocr_feat)
        
        # 合并所有样本
        ocr_features = torch.cat(ocr_features_list, dim=0)
        # shape: (batch_size, 64, hidden_size)
        
        return ocr_features

    def concat_token_sequence(
        self, inputs: BatchFeature, ocr_features: Optional[torch.Tensor]
    ):
        """
        拼接 token 序列：将 OCR 特征添加到输入嵌入中
        
        ✅ 已支持 batch_size > 1
        """
        # 提取输入组件
        input_ids = inputs.get("input_ids", None)
        attention_mask = inputs.get("attention_mask", None)
        pixel_values = inputs.get("pixel_values", None)
        image_grid_thw = inputs.get("image_grid_thw", None)
        video_grid_thw = inputs.get("video_grid_thw", None)

        # 移动到设备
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

        # 获取词嵌入
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # 处理图像模态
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

        # 处理 OCR 模态
        if ocr_features is not None:
            ocr_embed = ocr_features.to(inputs_embeds.device, inputs_embeds.dtype)
            # ocr_embed shape: (batch_size, 64, hidden_size)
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

        # 更新 inputs
        inputs["input_ids"] = input_ids
        inputs["attention_mask"] = attention_mask
        
        return inputs, inputs_embeds

    # ========== ✅ 修改2: autoregressive_forward 支持批处理 ==========
    def autoregressive_forward(
        self,
        inputs: BatchFeature,
        questions: Optional[List[str]] = None,
        ocr_res: Optional[List[OcrRes]] = None,
    ):
        """
        自回归生成（推理模式）
        
        ✅ 现在支持 batch_size > 1
        """
        # 处理 OCR 特征（批处理）
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            ocr_features = self.process_ocr_features_batch(questions, ocr_res)

        # 拼接所有模态
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # 生成
        with torch.no_grad():
            generated_ids = self.model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=inputs["attention_mask"],
                max_new_tokens=self.max_new_tokens,  # ✅ 修复：使用实例变量而非硬编码
                do_sample=False,
            )

        decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return decoded

    # ========== ✅ 修改3: forward 支持批处理 ==========
    def forward(
        self,
        inputs: BatchFeature,
        labels: torch.Tensor,
        questions: Optional[List[str]] = None,
        ocr_res: Optional[List[OcrRes]] = None,
    ):
        """
        前向传播（训练模式）
        
        ✅ 现在支持 batch_size > 1
        """
        # 处理 OCR 特征（批处理）
        if ocr_res is None or questions is None:
            ocr_features = None
        else:
            ocr_features = self.process_ocr_features_batch(questions, ocr_res)

        # 拼接所有模态
        inputs, inputs_embeds = self.concat_token_sequence(inputs, ocr_features)

        # 调整标签
        if ocr_features is not None:
            ocr_len = ocr_features.shape[1]  # 64
            batch_size = labels.size(0)
            pad_ignore = torch.full(
                (batch_size, ocr_len),  # ✅ 使用实际的 batch_size
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([pad_ignore, labels], dim=1)

        # 前向传播
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=inputs["attention_mask"],
            labels=labels,
        )
        
        return out

    # ========== SPIN Loss 相关方法 ==========
    
    @torch.no_grad()
    def generate_sequences(self, model, batch, ocr_features):
        """
        使用给定的模型生成序列（用于SPIN Loss）

        ✅ 已支持 batch_size > 1
        ✅ 双GPU优化：自动处理设备转移
        """
        model.eval()

        # 获取模型所在设备
        model_device = next(model.parameters()).device

        inputs = batch['inputs']
        labels = batch['labels']

        # 拼接OCR特征
        inputs_copy = {k: v.clone() if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}
        inputs_updated, inputs_embeds = self.concat_token_sequence(inputs_copy, ocr_features)

        # 将数据移到模型所在设备
        inputs_embeds = inputs_embeds.to(model_device)
        inputs_updated = {k: v.to(model_device) if isinstance(v, torch.Tensor) else v
                         for k, v in inputs_updated.items()}
        labels = labels.to(model_device)
        
        # 找到每个样本中label开始的位置
        batch_size = labels.shape[0]
        label_start_positions = []
        for i in range(batch_size):
            valid_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
            if len(valid_positions) > 0:
                label_start_positions.append(valid_positions[0].item())
            else:
                label_start_positions.append(inputs_updated["input_ids"].shape[1])
        
        # 生成序列
        prompt_embeds_list = []
        prompt_attention_mask_list = []
        
        for i in range(batch_size):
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
                pad_embeds = torch.zeros(pad_len, embeds.shape[-1], 
                                        device=embeds.device, dtype=embeds.dtype)
                embeds = torch.cat([embeds, pad_embeds], dim=0)
                mask = F.pad(mask, (0, pad_len), value=0)
            prompt_embeds_padded.append(embeds)
            prompt_attention_mask_padded.append(mask)
        
        prompt_embeds_padded = torch.stack(prompt_embeds_padded)
        prompt_attention_mask_padded = torch.stack(prompt_attention_mask_padded)

        # ✅ 释放不再需要的列表，避免内存泄漏
        del prompt_embeds_list, prompt_attention_mask_list

        # 生成
        generated_ids = model.generate(
            inputs_embeds=prompt_embeds_padded,
            attention_mask=prompt_attention_mask_padded,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.model.config.pad_token_id,
            eos_token_id=self.model.config.eos_token_id,
        )

        # ✅ 释放生成时使用的embeddings，避免内存泄漏
        del prompt_embeds_padded, prompt_attention_mask_padded, inputs_embeds
        
        # 构造labels
        generated_labels = generated_ids.clone()
        for i in range(batch_size):
            prompt_len = label_start_positions[i]
            if prompt_len < generated_labels.shape[1]:
                generated_labels[i, :prompt_len] = -100
        
        # 构造attention_mask
        pad_token_id = self.model.config.pad_token_id if self.model.config.pad_token_id is not None else self.processor.tokenizer.pad_token_id
        generated_attention_mask = torch.ones_like(generated_ids, dtype=torch.long)
        if pad_token_id is not None:
            generated_attention_mask = generated_attention_mask.masked_fill(
                generated_ids == pad_token_id, 0
            )

        # 将结果移回主设备（训练设备）
        main_device = batch['inputs']['input_ids'].device
        result = {
            'input_ids': generated_ids.to(main_device),
            'attention_mask': generated_attention_mask.to(main_device),
            'labels': generated_labels.to(main_device),
        }

        # ✅ 释放生成的中间张量，避免内存泄漏
        del generated_ids, generated_attention_mask, generated_labels
        del inputs_copy, inputs_updated
        # 如果在不同设备上，清理该设备的缓存
        if model_device != main_device:
            torch.cuda.empty_cache()

        return result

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

        # 逐行比较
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
        """计算log probabilities - 优化内存版本"""
        # ✅ 不使用 .contiguous()，避免创建大的内存副本
        shift_logits = logits[:, :-1, :]  # 视图，不创建副本
        shift_labels = labels[:, 1:]

        # 计算 log softmax
        log_probs_all = F.log_softmax(shift_logits, dim=-1)

        batch_size, seq_len, vocab_size = shift_logits.shape
        gather_index = shift_labels.unsqueeze(-1).clamp(min=0)
        selected_log_probs = torch.gather(log_probs_all, dim=-1, index=gather_index).squeeze(-1)

        mask = (shift_labels != -100).float()
        selected_log_probs = selected_log_probs * mask

        sum_log_probs = selected_log_probs.sum(dim=-1)
        count = mask.sum(dim=-1).clamp(min=1)
        avg_log_probs = sum_log_probs / count

        # ✅ 立即释放中间张量，防止内存累积
        del shift_logits, shift_labels, log_probs_all, selected_log_probs
        del mask, sum_log_probs, count, gather_index

        return avg_log_probs

    def compute_spdr_loss(
        self,
        policy_logits: torch.FloatTensor,
        policy_real_logps: torch.FloatTensor,
        policy_generated_logps: torch.FloatTensor,
        opponent_real_logps: torch.FloatTensor,
        opponent_generated_logps: torch.FloatTensor,
        labels: torch.LongTensor,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """
        计算 SP-DR loss (RDM + GFL)

        Returns:
            total_loss: Combined loss
            rdm_loss: RDM loss component
            gfl_loss: GFL loss component
            real_rewards: Rewards for real data
            generated_rewards: Rewards for generated data
        """

        # 动态调整温度
        if self.trainer is not None and self.trainer.max_steps > 0:
            progress = self.global_step / self.trainer.max_steps
            self.beta = self.min_beta + progress * (self.max_beta - self.min_beta)

        # 计算 RDM Loss
        rdm_losses, real_rewards, generated_rewards = compute_rdm_loss(
            policy_real_logps=policy_real_logps,
            policy_generated_logps=policy_generated_logps,
            opponent_real_logps=opponent_real_logps,
            opponent_generated_logps=opponent_generated_logps,
            beta=self.beta,
            loss_type=self.loss_type,
        )

        # 计算 GFL Loss
        gfl_loss = compute_gfl_loss(
            logits=policy_logits,
            labels=labels,
            ignore_index=-100,
        )

        # 组合损失
        rdm_loss_mean = rdm_losses.mean()
        total_loss = rdm_loss_mean + self.gfl_lambda * gfl_loss

        return total_loss, rdm_loss_mean, gfl_loss, real_rewards, generated_rewards

    # ========== ✅ 修改4: training_step 支持批处理 ==========
    def training_step(self, batch, batch_idx):
        """
        PyTorch Lightning 训练步骤

        ✅ 现在支持 batch_size > 1
        """

        if not self.use_spdr_loss:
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
            # ========== SP-DR Loss 训练 ==========

            # 1. 处理OCR特征（批处理）
            questions = batch["questions"]
            ocr_res = batch["ocr_res"]

            if ocr_res is None or questions is None:
                ocr_features = None
            else:
                # ✅ 使用批处理方法
                ocr_features = self.process_ocr_features_batch(questions, ocr_res)

            real_batch_size = batch['inputs']['input_ids'].shape[0]

            # 2. 生成序列
            with torch.no_grad():
                # ✅ 双GPU优化：generate_sequences 内部会处理设备转移
                generated_inputs = self.generate_sequences(self.ref_model, batch, ocr_features)

            # ✅ 强制清理GPU缓存
            torch.cuda.empty_cache()

            # 3. 构造real inputs
            inputs_copy = {k: v.clone() if isinstance(v, torch.Tensor) else v
                          for k, v in batch['inputs'].items()}
            inputs_updated, real_inputs_embeds = self.concat_token_sequence(inputs_copy, ocr_features)

            # ✅ 释放inputs_copy，避免内存泄漏
            del inputs_copy
            
            # 调整labels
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
            
            # 4. 构造generated inputs
            generated_inputs_copy = {
                'input_ids': generated_inputs['input_ids'],
                'attention_mask': generated_inputs['attention_mask'],
                'pixel_values': None,
                'image_grid_thw': None,
            }
            generated_inputs_updated, generated_inputs_embeds = self.concat_token_sequence(
                generated_inputs_copy, ocr_features
            )
            
            # 5. Padding到相同长度
            max_len = max(real_inputs_embeds.shape[1], generated_inputs_embeds.shape[1])
            
            if real_inputs_embeds.shape[1] < max_len:
                pad_size = max_len - real_inputs_embeds.shape[1]
                pad_embeds = torch.zeros(
                    real_inputs_embeds.shape[0], pad_size, real_inputs_embeds.shape[2],
                    device=real_inputs_embeds.device, dtype=real_inputs_embeds.dtype
                )
                real_inputs_embeds = torch.cat([real_inputs_embeds, pad_embeds], dim=1)
            
            if generated_inputs_embeds.shape[1] < max_len:
                pad_size = max_len - generated_inputs_embeds.shape[1]
                pad_embeds = torch.zeros(
                    generated_inputs_embeds.shape[0], pad_size, generated_inputs_embeds.shape[2],
                    device=generated_inputs_embeds.device, dtype=generated_inputs_embeds.dtype
                )
                generated_inputs_embeds = torch.cat([generated_inputs_embeds, pad_embeds], dim=1)
            
            attention_mask_padded, generated_attention_mask_padded = self.pad_to_same_length(
                inputs_updated['attention_mask'], generated_inputs_updated['attention_mask'],
                pad_token_id=0
            )
            labels_padded, generated_labels_padded = self.pad_to_same_length(
                labels, generated_inputs['labels'],
                pad_token_id=-100
            )
            
            # 6. 合并batch
            combined_inputs_embeds = torch.cat([real_inputs_embeds, generated_inputs_embeds], dim=0)
            combined_attention_mask = torch.cat([attention_mask_padded, generated_attention_mask_padded], dim=0)
            combined_labels = torch.cat([labels_padded, generated_labels_padded], dim=0)

            # ✅ 释放不再需要的中间张量
            del real_inputs_embeds, generated_inputs_embeds
            del attention_mask_padded, generated_attention_mask_padded
            del labels_padded, generated_labels_padded
            del inputs_updated, generated_inputs_updated, generated_inputs_copy, generated_inputs

            # 7. Forward pass (policy) - 保留 logits 用于 GFL loss
            outputs = self.model(
                inputs_embeds=combined_inputs_embeds,
                attention_mask=combined_attention_mask,
            )
            logits = outputs.logits

            # 8. Forward pass (reference)
            with torch.no_grad():
                # ✅ 双GPU优化：将数据移到ref_model所在的设备
                ref_device = next(self.ref_model.parameters()).device
                ref_inputs_embeds = combined_inputs_embeds.to(ref_device)
                ref_attention_mask = combined_attention_mask.to(ref_device)

                ref_outputs = self.ref_model(
                    inputs_embeds=ref_inputs_embeds,
                    attention_mask=ref_attention_mask,
                )
                ref_logits = ref_outputs.logits

                # ✅ 释放GPU 1上的中间张量
                del ref_inputs_embeds, ref_attention_mask, ref_outputs

            # 9. Masked labels
            masked_labels = self.make_masked_labels(combined_labels, real_batch_size)

            # 10. 计算log probs
            policy_log_probs = self.compute_log_probs(logits, masked_labels)

            # ✅ 计算opponent_log_probs（优化单/双GPU模式）
            with torch.no_grad():
                main_device = combined_inputs_embeds.device
                ref_device = ref_logits.device

                # 检查是否需要跨设备传输
                if main_device != ref_device:
                    # 双GPU模式：将ref_logits移回主设备
                    ref_logits_main = ref_logits.to(main_device)
                    del ref_logits  # 释放原设备上的ref_logits
                    opponent_log_probs = self.compute_log_probs(ref_logits_main, masked_labels)
                    del ref_logits_main
                else:
                    # 单GPU模式：直接使用ref_logits，避免不必要的拷贝
                    opponent_log_probs = self.compute_log_probs(ref_logits, masked_labels)
                    del ref_logits  # 立即释放

            policy_real_probs = policy_log_probs[:real_batch_size]
            policy_generated_probs = policy_log_probs[real_batch_size:]
            opponent_real_probs = opponent_log_probs[:real_batch_size]
            opponent_generated_probs = opponent_log_probs[real_batch_size:]

            # 11. SP-DR Loss (RDM + GFL)
            # 提取 real data 的 logits 和 labels 用于 GFL loss
            policy_real_logits = logits[:real_batch_size]
            real_labels = combined_labels[:real_batch_size]

            loss, rdm_loss, gfl_loss, real_rewards, generated_rewards = self.compute_spdr_loss(
                policy_logits=policy_real_logits,
                policy_real_logps=policy_real_probs,
                policy_generated_logps=policy_generated_probs,
                opponent_real_logps=opponent_real_probs,
                opponent_generated_logps=opponent_generated_probs,
                labels=real_labels,
            )

            # ✅ 释放不再需要的张量
            del logits, outputs, policy_real_logits

            # 12. 记录指标
            self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            self.log('train_rdm_loss', rdm_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            self.log('train_gfl_loss', gfl_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            self.log('beta', self.beta, prog_bar=True, on_step=True)
            self.log('gfl_lambda', self.gfl_lambda, on_step=True)
            # ✅ 添加 .detach() 防止计算图累积导致内存泄漏
            self.log('real_rewards', real_rewards.mean().detach(), on_step=True, on_epoch=True)
            self.log('generated_rewards', generated_rewards.mean().detach(), on_step=True, on_epoch=True)
            self.log('policy_real_logps', policy_real_probs.mean().detach(), on_step=True)
            self.log('policy_generated_logps', policy_generated_probs.mean().detach(), on_step=True)

            mask_ratio = (masked_labels == -100).float().mean()
            self.log('mask_ratio', mask_ratio, on_step=True)

            # ✅ 释放所有中间张量
            del policy_log_probs, opponent_log_probs
            del policy_real_probs, policy_generated_probs
            del opponent_real_probs, opponent_generated_probs
            del combined_inputs_embeds, combined_attention_mask, combined_labels
            del masked_labels, real_rewards, generated_rewards, real_labels
            del rdm_loss, gfl_loss

            # ✅ 强制清理GPU缓存，防止内存泄漏
            torch.cuda.empty_cache()

            return loss

    def validation_step(self, batch, batch_idx):
        """
        PyTorch Lightning 验证步骤
        
        ✅ 现在支持 batch_size > 1
        """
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
        
        # 生成样本
        if batch_idx == 0:
            with torch.no_grad():
                sample_output = self.autoregressive_forward(
                    inputs=batch["inputs_prompt"],
                    questions=batch["questions"],
                    ocr_res=batch["ocr_res"],
                )
                # 只记录第一个样本
                sample_text = f"Q: {batch['questions'][0]}\nA (pred): {sample_output[0]}\nA (true): {batch['answers'][0]}"
                logger.debug(
                    f"\nValidation sample (Epoch {self.current_epoch}):\n{sample_text}\n"
                )

    def on_train_epoch_end(self):
        """每个epoch结束时的回调"""
        self.current_epoch_num += 1
        
        if self.use_spin_loss and self.current_epoch_num % self.update_ref_model_every_n_epochs == 0:
            self._update_ref_model()

    def configure_optimizers(self):
        """配置优化器"""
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