import lightning as L
import torch
import torch.nn.functional as F
from transformers import Qwen2_5_VLForConditionalGeneration
from typing import Tuple, Optional
import copy


class Qwen_2_5_VL_Custom(L.LightningModule):
    def __init__(
        self, 
        lr: float = 1e-4, 
        weight_decay: float = 0.01,
        freeze_qwen: bool = True,
        activate_image_features: bool = True,
        min_beta: float = 0.1,
        max_beta: float = 0.5,
        loss_type: str = "sigmoid",
        max_new_tokens: int = 512,
        update_ref_model_every_n_epochs: int = 1,
    ):
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay
        self.freeze_qwen = freeze_qwen
        self.activate_image_features = activate_image_features
        
        # Spin loss 参数
        self.min_beta = min_beta
        self.max_beta = max_beta
        self.beta = min_beta
        self.loss_type = loss_type
        self.max_new_tokens = max_new_tokens
        self.update_ref_model_every_n_epochs = update_ref_model_every_n_epochs
        
        # ========== 1. 加载预训练的 Qwen 2.5 VL 模型 ==========
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            trust_remote_code=True,
            torch_dtype="auto",
            device_map=None,
        )
        
        # ========== 2. 初始化 Reference Model ==========
        self.ref_model = None
        self._init_ref_model()
        
        # 冻结参数
        if self.freeze_qwen:
            self._freeze_qwen_parameters()
            
        # 保存配置
        self.save_hyperparameters()
        
        # 用于记录当前epoch
        self.current_epoch_num = 0

    def _init_ref_model(self):
        """初始化reference model为当前model的副本"""
        print("Initializing reference model...")
        self.ref_model = copy.deepcopy(self.model)
        # 冻结ref_model的所有参数
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        print("Reference model initialized and frozen.")

    def _update_ref_model(self):
        """更新reference model为当前model的副本"""
        print(f"Updating reference model at epoch {self.current_epoch}")
        # 删除旧的ref_model以释放内存
        if self.ref_model is not None:
            del self.ref_model
            torch.cuda.empty_cache()
        
        # 创建新的ref_model
        self.ref_model = copy.deepcopy(self.model)
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        print("Reference model updated.")

    def _freeze_qwen_parameters(self):
        """冻结Qwen模型的参数（除了visual部分）"""
        for name, param in self.model.named_parameters():
            if "visual" not in name:
                param.requires_grad = False
        print("Qwen parameters frozen (except visual)")

    def forward(self, pixel_values, input_ids, attention_mask, image_grid_thw, labels=None):
        """前向传播"""
        outputs = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            labels=labels,
        )
        return outputs

    @torch.no_grad()
    def generate_sequences(self, model, inputs):
        """使用给定的模型生成序列
        
        Args:
            model: 用于生成的模型（通常是ref_model）
            inputs: 包含input_ids, attention_mask, pixel_values等的字典
            
        Returns:
            generated_inputs: 包含生成的input_ids, attention_mask, labels的字典
        """
        model.eval()
        
        # 提取输入
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        pixel_values = inputs.get('pixel_values')
        image_grid_thw = inputs.get('image_grid_thw')
        labels = inputs['labels']
        
        # 找到每个样本中label开始的位置（第一个不是-100的位置）
        label_start_positions = []
        for i in range(labels.shape[0]):
            valid_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
            if len(valid_positions) > 0:
                label_start_positions.append(valid_positions[0].item())
            else:
                label_start_positions.append(input_ids.shape[1])
        
        # 生成序列（只保留prompt部分）
        prompt_input_ids = []
        prompt_attention_mask = []
        for i in range(input_ids.shape[0]):
            start_pos = label_start_positions[i]
            prompt_input_ids.append(input_ids[i, :start_pos])
            prompt_attention_mask.append(attention_mask[i, :start_pos])
        
        # Padding到相同长度
        max_prompt_len = max(len(p) for p in prompt_input_ids)
        prompt_input_ids_padded = torch.stack([
            F.pad(p, (0, max_prompt_len - len(p)), value=self.model.config.pad_token_id)
            for p in prompt_input_ids
        ])
        prompt_attention_mask_padded = torch.stack([
            F.pad(m, (0, max_prompt_len - len(m)), value=0)
            for m in prompt_attention_mask
        ])
        
        # 生成新的response
        generate_kwargs = {
            'input_ids': prompt_input_ids_padded,
            'attention_mask': prompt_attention_mask_padded,
            'max_new_tokens': self.max_new_tokens,
            'do_sample': False,
            'num_beams': 1,
            'pad_token_id': self.model.config.pad_token_id,
            'eos_token_id': self.model.config.eos_token_id,
        }
        
        if pixel_values is not None:
            generate_kwargs['pixel_values'] = pixel_values
            generate_kwargs['image_grid_thw'] = image_grid_thw
        
        generated_ids = model.generate(**generate_kwargs)
        
        # 构造生成的labels（将prompt部分mask为-100）
        generated_labels = generated_ids.clone()
        for i in range(generated_labels.shape[0]):
            generated_labels[i, :label_start_positions[i]] = -100
        
        # 构造attention_mask
        generated_attention_mask = (generated_ids != self.model.config.pad_token_id).long()
        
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
        """使用LCS算法mask掉真实标签和生成标签的公共子序列
        
        Args:
            labels: 合并后的labels，前半部分是真实标签，后半部分是生成标签
            real_batch_size: 真实batch size
            
        Returns:
            masked_labels: mask后的labels
        """
        true_labels = labels[:real_batch_size].clone()
        pseudo_labels = labels[real_batch_size:].clone()

        def longest_common_subsequence(seq1, seq2):
            """计算最长公共子序列"""
            # 过滤掉-100
            seq1_filtered = [x for x in seq1 if x != -100]
            seq2_filtered = [x for x in seq2 if x != -100]
            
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

    def compute_log_probs(self, logits, input_ids, labels, temperature=1.0):
        """计算给定logits在labels位置的log probabilities
        
        Args:
            logits: 模型输出的logits (batch_size, seq_len, vocab_size)
            input_ids: 输入的token ids
            labels: 标签，-100表示需要mask的位置
            temperature: 温度参数
            
        Returns:
            log_probs: 每个样本的平均log probability
            addtion_log_probs: 额外的log probability（可选）
        """
        # Shift logits and labels
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # 计算log probabilities
        log_probs_all = F.log_softmax(shift_logits / temperature, dim=-1)
        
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
        count = mask.sum(dim=-1).clamp(min=1)  # 避免除以0
        avg_log_probs = sum_log_probs / count
        
        return avg_log_probs, None  # 第二个返回值保持兼容性

    def spin_loss(
        self,
        policy_real_logps: torch.FloatTensor,
        policy_generated_logps: torch.FloatTensor,
        opponent_real_logps: torch.FloatTensor,
        opponent_generated_logps: torch.FloatTensor,
        reference_free: bool = False,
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
        """训练步骤 - 使用Difference-Aware Spin Loss"""
        
        # 提取输入数据
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        pixel_values = batch.get('pixel_values')
        image_grid_thw = batch.get('image_grid_thw')
        labels = batch['labels']
        real_batch_size = input_ids.shape[0]
        
        # ========== 1. 生成序列 ==========
        with torch.no_grad():
            generated_inputs = self.generate_sequences(self.ref_model, batch)
        
        # ========== 2. Padding到相同长度 ==========
        input_ids_padded, generated_input_ids_padded = self.pad_to_same_length(
            input_ids, generated_inputs['input_ids'], 
            pad_token_id=self.model.config.pad_token_id
        )
        attention_mask_padded, generated_attention_mask_padded = self.pad_to_same_length(
            attention_mask, generated_inputs['attention_mask'], 
            pad_token_id=0
        )
        labels_padded, generated_labels_padded = self.pad_to_same_length(
            labels, generated_inputs['labels'], 
            pad_token_id=-100
        )
        
        # ========== 3. 合并batch ==========
        combined_input_ids = torch.cat([input_ids_padded, generated_input_ids_padded], dim=0)
        combined_attention_mask = torch.cat([attention_mask_padded, generated_attention_mask_padded], dim=0)
        combined_labels = torch.cat([labels_padded, generated_labels_padded], dim=0)
        
        # 复制pixel_values和image_grid_thw
        if pixel_values is not None:
            combined_pixel_values = torch.cat([pixel_values, pixel_values], dim=0)
            combined_image_grid_thw = torch.cat([image_grid_thw, image_grid_thw], dim=0)
        else:
            combined_pixel_values = None
            combined_image_grid_thw = None
        
        # ========== 4. Forward pass (policy model) ==========
        outputs = self.model(
            input_ids=combined_input_ids,
            attention_mask=combined_attention_mask,
            pixel_values=combined_pixel_values,
            image_grid_thw=combined_image_grid_thw,
        )
        logits = outputs.logits
        
        # ========== 5. Forward pass (reference model) ==========
        with torch.no_grad():
            ref_outputs = self.ref_model(
                input_ids=combined_input_ids,
                attention_mask=combined_attention_mask,
                pixel_values=combined_pixel_values,
                image_grid_thw=combined_image_grid_thw,
            )
            ref_logits = ref_outputs.logits
        
        # ========== 6. 使用LCS构造masked labels ==========
        masked_labels = self.make_masked_labels(combined_labels, real_batch_size)
        
        # ========== 7. 计算log probabilities ==========
        policy_log_probs, _ = self.compute_log_probs(logits, combined_input_ids, masked_labels, 1.0)
        opponent_log_probs, _ = self.compute_log_probs(ref_logits, combined_input_ids, masked_labels, 1.0)
        
        # 分离real和generated
        policy_real_probs = policy_log_probs[:real_batch_size]
        policy_generated_probs = policy_log_probs[real_batch_size:]
        opponent_real_probs = opponent_log_probs[:real_batch_size]
        opponent_generated_probs = opponent_log_probs[real_batch_size:]
        
        # ========== 8. 计算Spin Loss ==========
        loss, real_rewards, generated_rewards = self.spin_loss(
            policy_real_probs,
            policy_generated_probs,
            opponent_real_probs,
            opponent_generated_probs,
            reference_free=False
        )
        
        # 取平均loss
        loss = loss.mean()
        
        # ========== 9. 记录指标 ==========
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log('beta', self.beta, prog_bar=True, on_step=True)
        self.log('real_rewards', real_rewards.mean(), on_step=True, on_epoch=True)
        self.log('generated_rewards', generated_rewards.mean(), on_step=True, on_epoch=True)
        self.log('policy_real_logps', policy_real_probs.mean(), on_step=True)
        self.log('policy_generated_logps', policy_generated_probs.mean(), on_step=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        """验证步骤 - 使用标准的交叉熵loss"""
        outputs = self(
            pixel_values=batch.get('pixel_values'),
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            image_grid_thw=batch.get('image_grid_thw'),
            labels=batch['labels']
        )
        
        loss = outputs.loss
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        
        return loss

    def on_train_epoch_end(self):
        """每个epoch结束时的回调"""
        self.current_epoch_num += 1
        
        # 每N个epoch更新一次reference model
        if self.current_epoch_num % self.update_ref_model_every_n_epochs == 0:
            self._update_ref_model()

    def configure_optimizers(self):
        """配置优化器"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        return optimizer
