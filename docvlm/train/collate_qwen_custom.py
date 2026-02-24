from typing import List, Dict, Any
from PIL.Image import Image
import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info  # official utility # Qwen 官方工具函数
from transformers import BatchFeature


class QwenCustomDataCollator:
    """
    Expects each batch item to be a dict with:
      {
        "image": PIL.Image.Image,
        "question": str,
        "answer": str,       # supervisor text
        "ocr_res": ...       # passed through unchanged
      }
    """

    """
    自定义数据整理器，用于 Qwen VL 模型的训练
    
    功能：
    1. 将批次数据整理成模型可接受的格式
    2. 处理图像和文本的组合输入
    3. 创建用于训练的标签（labels），对提示部分进行掩码
    
    输入格式要求：
    每个批次项应该是一个字典，包含：
      {
        "image": PIL.Image.Image,  # PIL 图像对象
        "question": str,            # 问题文本
        "answer": str,              # 标准答案（监督信号）
        "ocr_res": ...              # OCR 结果（原样传递）
      }
    """
    

    def __init__(
        self,
        processor: AutoProcessor,
        label_pad_token_id: int = -100, # 标签填充 token ID（-100 表示在损失计算中忽略）
    ):

        """
        初始化数据整理器
        
        Args:
            processor: Hugging Face 的预训练处理器，用于文本和图像编码
            label_pad_token_id: 用于标签填充的 token ID，默认 -100 会被损失函数忽略
        """
        
        self.processor = processor
        self.label_pad_token_id = label_pad_token_id

    def _build_texts_and_vision(self, question: str, image: Image, answer: str):
        """
        Returns (full_text, prompt_text, image_inputs, video_inputs) for one sample.
        - full_text   : user (image+question) + assistant(answer)
        - prompt_text : user (image+question) + assistant generation prompt
        """

        """
        构建单个样本的文本和视觉输入
        
        该方法为每个样本创建两种不同的文本格式：
        1. 完整对话：包含问题和答案（用于训练时计算损失）
        2. 仅提示：只包含问题（用于推理时生成答案）
        
        Args:
            question: 问题文本
            image: PIL 图像对象
            answer: 标准答案
            
        Returns:
            tuple: (full_text, prompt_text, image_inputs, video_inputs)
            - full_text: 完整对话文本（用户问题 + 助手答案）
            - prompt_text: 仅提示文本（用户问题 + 助手生成提示）
            - image_inputs: 处理后的图像输入
            - video_inputs: 视频输入（本例中为空）
        """
        

        # ========== 构建用户消息（图像 + 问题）==========
        # User turn (image + question)
        user_msg = {
            "role": "user",
            "content": [
                {"type": "image", "image": image}, # 图像内容
                {"type": "text", "text": question}, # 文本问题
            ],
        }

        # Full conversation with assistant answer
        # ========== 构建完整对话（包含答案）==========
        # 用于训练：模型需要看到完整的对话以计算损失
        
        messages_full = [
            user_msg, # 用户消息
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}, # 助手回答
        ]

        # 应用 chat template 将消息转换为文本格式
        # tokenize=False: 不进行分词，只返回文本字符串
        # add_generation_prompt=False: 不添加生成提示（因为已经有答案了）
        
        full_text = self.processor.apply_chat_template(
            messages_full, tokenize=False, add_generation_prompt=False
        )

        # Prompt-only conversation (no answer, just the assistant prefix)
        # ========== 构建仅提示对话（不包含答案）==========
        # 用于推理：模型只看到问题，需要生成答案
        
        messages_prompt = [user_msg] # 只有用户消息

        # add_generation_prompt=True: 添加助手的生成提示前缀（例如 "assistant: "）
        prompt_text = self.processor.apply_chat_template(
            messages_prompt, tokenize=False, add_generation_prompt=True
        )

        # Vision inputs (same whether prompt-only or full; images come from the user turn)
        # ========== 处理视觉信息 ==========
        # 使用 Qwen 官方工具提取和处理图像/视频数据
        # 注意：这里使用 messages_full，因为图像来自用户消息，两种情况下都相同
        
        image_inputs, video_inputs = process_vision_info(messages_full)

        return full_text, prompt_text, image_inputs, video_inputs

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:

        """
        数据整理的主函数，处理一个批次的数据
        
        工作流程：
        1. 遍历批次中的每个样本，构建文本和视觉输入
        2. 批量编码完整对话（用于训练）
        3. 批量编码仅提示对话（用于获取提示长度）
        4. 创建标签：对提示部分进行掩码（设为 -100）
        5. 返回整理后的批次数据
        
        Args:
            batch: 包含多个样本字典的列表
            
        Returns:
            dict: 整理后的批次数据，包含模型输入、标签等
        """
        
        # Prepare batch lists
        # ========== 准备批次列表 ==========
        texts_full: List[str] = []      # 完整对话文本列表
        texts_prompt: List[str] = []    # 仅提示文本列表
        images_batch = []               # 图像列表
        questions: List[str] = []       # 问题列表
        ocr_list = []                   # OCR 结果列表

        # ========== 遍历批次中的每个样本 ==========
        for item in batch:
            # 提取样本数据
            image: Image = item["image"]
            question: str = item["question"]
            answer: str = item["answer"]

            # 构建该样本的文本和视觉输入
            full_text, prompt_text, image_inputs, video_inputs = (
                self._build_texts_and_vision(
                    question=question, image=image, answer=answer
                )
            )

            # 添加到批次列表
            texts_full.append(full_text)
            texts_prompt.append(prompt_text)
            images_batch.append(image_inputs)

            questions.append(question)
            ocr_list.append(item["ocr_res"])

        # 1) Encode FULL sequences (user + assistant) in a single batched call

        # ========== 1. 编码完整序列（用户 + 助手）==========
        # 这是用于训练的输入，包含完整对话
        model_inputs: BatchFeature = self.processor(
            text=texts_full,
            images=images_batch,
            padding=True,  # pad across the WHOLE batch
            truncation=True,
            # max_length=self.max_length,
            return_tensors="pt",
        )

        # 2) Encode PROMPT-ONLY sequences to get the prompt lengths per sample

        # ========== 2. 编码仅提示序列（获取提示长度）==========
        # 这用于确定每个样本中提示部分的长度
        # 我们需要知道提示有多长，以便在标签中掩码掉这部分（不计算损失）
        prompt_inputs: BatchFeature = self.processor(
            text=texts_prompt,
            images=images_batch,
            padding=True,
            truncation=True,
            # max_length=self.max_length,
            return_tensors="pt",
        )

        # ========== 3. 提取关键张量 ==========
        input_ids: torch.Tensor = model_inputs["input_ids"]  # (B, T_full)
        attn_mask: torch.Tensor = model_inputs["attention_mask"]  # (B, T_full)
        # True prompt length per sample = number of non-pad tokens in the prompt-only encoding

        # 计算每个样本的真实提示长度
        # 通过统计提示编码中的非填充 token 数量
        prompt_lens: torch.Tensor = prompt_inputs["attention_mask"].sum(dim=1)  # (B,)

        # ========== 4. 构建标签（Labels）==========
        # 标签用于计算损失，我们只想在答案部分计算损失
        
        # 3) Build labels: copy input_ids, mask prompt and pad tokens to -100
        # 首先，复制 input_ids 作为初始标签
        labels = input_ids.clone()

        # 对每个样本，将提示部分的标签设为 -100（忽略损失）
        for i, pl in enumerate(prompt_lens.tolist()):

            # pl 是该样本的提示长度
            # 将从开头到提示结束的所有 token 标记为 -100
            
            labels[i, :pl] = (
                self.label_pad_token_id
            )  # ignore loss on everything before assistant content

        # Also ignore pad positions anywhere

        # 原理：
        # - 完整序列 = [提示 token] + [答案 token] + [填充 token]
        # - 我们只想计算答案部分的损失
        # - 提示部分（前 pl 个 token）设为 -100
        # - 后面的答案部分保留原始 token IDs

        # 同时忽略所有填充位置的损失
        # 找到 attention_mask 为 0 的位置（填充位置），将对应标签设为 -100
        labels = labels.masked_fill(attn_mask == 0, self.label_pad_token_id)

        # Wrap as BatchFeature so downstream matches your LightningModule

        # ========== 5. 包装为 BatchFeature 对象 ==========
        # BatchFeature 是 Hugging Face 的标准批次格式
        batch_feature = BatchFeature(model_inputs)
        prompt_inputs = BatchFeature(prompt_inputs)

        # ========== 6. 返回整理后的批次数据 ==========
        return {
            # 训练用的完整输入（包含 input_ids, attention_mask, pixel_values, image_grid_thw 等）
            "inputs": batch_feature,  # For training purpose, BatchFeature with input_ids, attention_mask, pixel_values, image_grid_thw, ...

            # 推理用的仅提示输入（用于一致性检查或推理）
            "inputs_prompt": prompt_inputs,  # For inference purpose, BatchFeature with input_ids, attention_mask, pixel_values, image_grid_thw, .
            
            # 标签张量 (B, T_full)，提示和填充部分已掩码为 -100
            "labels": labels,  # LongTensor (B, T_full) with -100 masking

            # 额外信息，原样传递
            "ocr_res": ocr_list, # OCR 识别结果
            "questions": questions, # 问题文本
            "answers": [item["answer"] for item in batch],  # 标准答案
            # "images": images_batch # Not used
        }
