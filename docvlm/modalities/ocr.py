from typing import List
from pydantic import BaseModel
import torch

from transformers import AutoModelForCausalLM, T5Model
from transformers import AutoTokenizer, AutoModelForCausalLM


class OcrFormat(BaseModel):

    """
    单个 OCR 识别结果的格式
    
    属性：
        text: OCR 识别出的文本内容
        poly: 文本框的多边形坐标（8 个值）
              [left, top, right, top, right, bottom, left, bottom]
              即四个角点的坐标：左上、右上、右下、左下
    
    示例：
        text: "Total Amount"
        poly: [100, 50, 300, 50, 300, 80, 100, 80]
              表示一个矩形框，左上角(100,50)，宽200，高30
    """
    
    text: str
    poly: List[int]  # 8 -> left, top, right, top, right, bottom, left, bottom  # 8 个值：4个角点的 (x, y) 坐标


class ImageSize(BaseModel):
    """
    图像尺寸
    
    属性：
        w: 图像宽度（像素）
        h: 图像高度（像素）
    """
    w: int
    h: int


class OcrRes(BaseModel):

    """
    完整的 OCR 识别结果
    
    属性：
        ocr_res: OCR 识别出的所有文本框列表
        img_size: 原始图像的尺寸
    
    示例：
        {
            "ocr_res": [
                {"text": "Invoice", "poly": [10, 10, 100, 10, 100, 30, 10, 30]},
                {"text": "Total: $500", "poly": [10, 50, 150, 50, 150, 70, 10, 70]}
            ],
            "img_size": {"w": 800, "h": 600}
        }
    """
    
    ocr_res: List[OcrFormat]
    img_size: ImageSize


    # ========== OCR 嵌入模块 ==========
    
class OCREmbedding(torch.nn.Module):
    """
    The OCR embedding that we are going to use is from the "A Bounding Box is Worth One Token" paper
    from the LayTextLLM.
    """

    """
    OCR 嵌入生成器
    
    基于论文 "A Bounding Box is Worth One Token" (LayTextLLM)
    
    核心思想：
    1. 每个 OCR 文本框由两部分组成：
       - 位置信息（bounding box）→ 用特殊 token 表示
       - 文本内容 → 正常编码
    
    2. 位置信息通过 layout_projector 编码成嵌入
    
    3. 最终将位置嵌入替换到对应的特殊 token 位置
    
    序列示例：
    原始文本框: "Invoice" at [10,10,100,30]
    编码为: [<BOX_TOKEN>, "Invoice"] 
    嵌入为: [layout_embed(10,10,100,30), text_embed("Invoice")]
    
    参考：
    https://github.com/LayTextLLM/LayTextLLM
    """
    

    def __init__(self, device=None):
        super().__init__()

        # ========== 特殊 Token 配置 ==========
        self.BOX_TOKEN = "<unk>" # 用于标记位置信息的特殊 token
        self.BOX_TOKEN_ID = 0    # 用于标记位置信息的特殊 token

        # ========== 输入模板 ==========
        # 将 OCR 结果和问题组合成提示
        self.INPUT_PROMPT_TEMPLATE = "given document <document>{ocr}</document>, answer following question: {question}\n## answer:"

        # Set the device (default to CUDA if available)
        # ========== 设置设备 ==========
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # ========== 加载 LayTextLLM 模型组件 ==========
        
        # LayTextLLM 是一个专门处理文档布局的模型
        self.laytext_tokenizer = AutoTokenizer.from_pretrained(
            "LayTextLLM/LayTextLLM-All", trust_remote_code=True, padding_side="left"
        )

        # 加载完整模型（临时）
        laytext_model = AutoModelForCausalLM.from_pretrained(
            "LayTextLLM/LayTextLLM-All", trust_remote_code=True
        ).to(self.device)
        
        # ========== 提取需要的组件 ==========
        # 1. input_embeddings: 将 token 转换为嵌入
        self.laytext_input_embeddings = laytext_model.get_input_embeddings()
        
        # 2. layout_projector: 将位置坐标转换为嵌入
        #    这是 LayTextLLM 的关键组件，专门处理空间位置信息
        self.laytext_layout_projector = laytext_model.layout_projector
        
        # We don't need to keep all the model loaded, just layout_projector and get_input_embeddings
        # ========== 释放不需要的模型部分 ==========
        # 我们只需要上面两个组件，不需要整个模型
        del laytext_model
        torch.cuda.empty_cache()
        
        # LayTextLLM 的嵌入维度是 4096
        self.ocr_embedding_dim = (
            4096  # The OCR embedding dimension is 4096 as per the LayTextLLM model
        )

    def generate_ocr_embedding(self, question: str, ocr_res: OcrRes) -> torch.Tensor:
        # https://github1s.com/LayTextLLM/LayTextLLM/blob/main/infer/laytextllm_inference.py

        """
        生成 OCR 嵌入
        
        工作流程：
        1. 遍历所有 OCR 文本框
        2. 为每个框添加 BOX_TOKEN，然后添加文本 tokens
        3. 收集所有归一化的位置坐标
        4. 构建完整的输入文本（包含问题）
        5. 生成文本嵌入
        6. 用位置嵌入替换 BOX_TOKEN 的嵌入
        
        参考实现：
        https://github1s.com/LayTextLLM/LayTextLLM/blob/main/infer/laytextllm_inference.py
        
        Args:
            question: 用户问题
            ocr_res: OCR 识别结果
            
        Returns:
            torch.Tensor: OCR 嵌入 (1, seq_len, 4096)
        """


        # ========== 1. 构建 token 序列和位置序列 ==========
        input_ids, input_polys = [], []
        
        for ocr in ocr_res.ocr_res:
            text = ocr.text  # OCR 文本
            poly = ocr.poly  # 位置坐标
            w, h = ocr_res.img_size.w, ocr_res.img_size.h   # 图像尺寸

            # 添加 BOX_TOKEN（标记这里有位置信息）
            input_ids += [self.BOX_TOKEN_ID]

            # 添加文本的 token IDs
            text_ids = self.laytext_tokenizer.encode(text, add_special_tokens=False)
            input_ids += text_ids

            # 归一化位置坐标（相对于图像尺寸）
            # 使用左上角和右下角的坐标：[x1/w, y1/h, x2/w, y2/h]
            normalized_poly = [poly[0] / w, poly[1] / h, poly[4] / w, poly[5] / h]
            input_polys.append(normalized_poly)

        # 示例结果：
        # input_ids = [0, 123, 456, 0, 789, 012, ...]  # 0 是 BOX_TOKEN_ID
        # input_polys = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], ...]

        # ========== 2. 准备输入数据 ==========
        # 获取模型参数所在的设备
        # Get the device of the model parameters
        device = next(self.laytext_input_embeddings.parameters()).device

        # 将位置坐标转换为张量
        layout_input = torch.as_tensor(input_polys, device=device).unsqueeze(0)
        # shape: (1, num_boxes, 4)

        # ========== 3. 构建完整的输入文本 ==========
        input_data = {
            "ocr": self.laytext_tokenizer.decode(input_ids), # 将 token IDs 解码回文本
            "question": question,
        }

        # 应用模板
        input_texts = self.INPUT_PROMPT_TEMPLATE.format(**input_data)

        # 重新编码完整的输入文本
        input_ids = self.laytext_tokenizer.encode(input_texts, add_special_tokens=False)
        input_ids = torch.as_tensor(input_ids, device=device).unsqueeze(0)
        # shape: (1, seq_len)

        
        # Special OCR Embedding in https://huggingface.co/LayTextLLM/LayTextLLM-Zero/blob/main/modeling_llama.py#L1191

        # 获取所有 token 的基础嵌入
        inputs_embeds = self.laytext_input_embeddings(input_ids.abs())
        # shape: (1, seq_len, 4096)

        # ========== 5. 生成位置嵌入 ==========
        # layout_projector: 将位置坐标 (x1, y1, x2, y2) 映射到嵌入空间
        layout_embeds = self.laytext_layout_projector(layout_input)

        # ========== 6. 替换 BOX_TOKEN 的嵌入为位置嵌入 ==========
        # 找到所有 BOX_TOKEN 的位置
        layout_mask = input_ids == self.BOX_TOKEN_ID

        for i in range(len(inputs_embeds)):
            # 获取 BOX_TOKEN 的所有位置索引
            true_indices = layout_mask[i].nonzero().squeeze(1)

            
            # 确保设备一致
            if layout_embeds.device != inputs_embeds.device:
                layout_embeds = layout_embeds.to(inputs_embeds.device)

            # Ensure dtypes match
            # 确保数据类型一致
            layout_embeds_casted = layout_embeds[i][: len(true_indices)].to(
                inputs_embeds.dtype
            )

            # 替换：将 BOX_TOKEN 位置的嵌入替换为对应的位置嵌入
            inputs_embeds[i][true_indices] = layout_embeds_casted

        # 最终结果：
        # 原始: [text_emb, text_emb, text_emb, ...]
        # 替换后: [layout_emb, text_emb, text_emb, layout_emb, text_emb, ...]
        #          ↑ BOX_TOKEN 位置被替换为位置嵌入
        
        return inputs_embeds
        # shape: (1, seq_len, 4096)

class OCRModule(torch.nn.Module):
    """
    In the DocVLM paper, they use DocFormerV2 encoder (a T5 encoder) to extract OCR features.
    It's a closed source model, so we will use a google T5 encoder with similar number of parameters to extract OCR features.
    """
    """
    OCR 特征提取模块（DocVLM 方法）
    
    架构：
    ┌──────────────────────────────────────────────┐
    │  Input: Question + OCR Results               │
    └──────────────────────────────────────────────┘
                    ↓
    ┌──────────────────────────────────────────────┐
    │  OCREmbedding (LayTextLLM)                   │
    │  - 文本 + 位置信息 → 嵌入 (4096 dim)         │
    └──────────────────────────────────────────────┘
                    ↓
    ┌──────────────────────────────────────────────┐
    │  Linear Layer                                 │
    │  - 4096 → 768 (T5 维度)                      │
    └──────────────────────────────────────────────┘
                    ↓
    ┌──────────────────────────────────────────────┐
    │  T5 Encoder                                   │
    │  - 编码所有 OCR 信息                          │
    └──────────────────────────────────────────────┘
                    ↓
    ┌──────────────────────────────────────────────┐
    │  Output: M=64 个特征向量 (64, 768)            │
    └──────────────────────────────────────────────┘
    
    论文背景：
    - DocVLM 论文使用 DocFormerV2 编码器（闭源）
    - 这里用 T5-base（223M 参数）替代
    - DocVLM 原始使用 344M 参数的编码器
    
    为什么使用 T5？
    - T5 是编码器-解码器架构，适合特征提取
    - 可以通过解码器生成固定长度的特征
    - 预训练充分，泛化能力强
    """

    def __init__(self, device=None):
        super().__init__()
        # Set the device (default to CUDA if available)
        # ========== 设置设备 ==========
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # ========== 1. OCR 嵌入层 ==========
        self.ocr_embedding = OCREmbedding(device=self.device)

        # ========== 2. T5 编码器 ==========
        # 使用 T5-base（223M 参数）
        # 注意：DocVLM 论文中使用的是 344M 参数的 DocFormerV2
        self.encoder = T5Model.from_pretrained("t5-base").to(
            self.device
        )  # 223M parameters != 344 in DocVLM paper
        self.encoder_dim = 768  # T5-base 的隐藏层维度

        # ========== 3. 维度对齐层 ==========
        # 将 LayTextLLM 的 4096 维嵌入投影到 T5 的 768 维
        self.linear_layer = torch.nn.Linear(
            self.ocr_embedding.ocr_embedding_dim, self.encoder_dim, bias=False
        ).to(self.device)

        # ========== 4. 输出特征数量 ==========
        # DocVLM 论文：OCR 模块返回 M=64 个特征向量
        self.M = 64  # In DocVLM paper, OCR Module returns M=64 features

    def forward(self, question: str, ocr_res: OcrRes) -> torch.Tensor:
        """
        extract_ocr_features
        """
        """
        提取 OCR 特征
        
        工作流程：
        1. 生成 OCR 嵌入（包含文本和位置信息）
        2. 投影到 T5 的维度
        3. 通过 T5 编码器处理
        4. 提取前 M=64 个特征向量
        
        为什么只取前 64 个？
        - 固定长度输出，便于后续处理
        - 类似于视觉 Transformer 中的 CLS token
        - DocVLM 论文的设计选择
        
        Args:
            question: 用户问题
            ocr_res: OCR 识别结果
            
        Returns:
            torch.Tensor: OCR 特征 (1, M=64, 768)
        """
        
        # ========== 1. 生成 OCR 嵌入 ==========
        # 使用 LayTextLLM 的方法，结合文本和位置信息
        ocr_embeddings = self.ocr_embedding.generate_ocr_embedding(question, ocr_res)
        ocr_embeddings = ocr_embeddings.to(self.device)


        # ========== 2. T5 解码器输入 ==========
        # T5 是编码器-解码器架构，需要提供解码器输入
        # 使用起始 token 作为解码器输入
        decoder_input_ids = torch.tensor(
            [[self.encoder.config.decoder_start_token_id]], device=self.device
        )
        res = self.encoder.forward(
            inputs_embeds=self.linear_layer(ocr_embeddings),
            decoder_input_ids=decoder_input_ids,  # 解码器输入
        )

        # ========== 4. 提取固定数量的特征 ==========
        # 只取前 M=64 个特征向量
        # 这些特征包含了整个文档的 OCR 信息的浓缩表示
        return res.last_hidden_state[
            :, : self.M, :
        ]  # Shape: (batch_size, M, encoder_dim) # shape: (1, M=64, encoder_dim=768)

"""
## 🔄 完整 OCR 处理流程图
```
┌─────────────────────────────────────────────────────────────┐
│                   输入数据                                   │
│  Question: "What is the total amount?"                       │
│  OCR Results:                                                │
│    - Text: "Invoice"    Poly: [10,10,100,30]                │
│    - Text: "Total: $500" Poly: [10,50,150,70]               │
│  Image Size: 800x600                                         │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              Step 1: OCREmbedding                            │
│                                                              │
│  1.1 构建序列                                                │
│  ┌────────────────────────────────────────┐                 │
│  │ [<BOX>, "Invoice", <BOX>, "Total: $500"]│                 │
│  │  ↑              ↑                       │                 │
│  │  位置标记      文本 token               │                 │
│  └────────────────────────────────────────┘                 │
│                                                              │
│  1.2 收集归一化位置                                          │
│  ┌────────────────────────────────────────┐                 │
│  │ [[0.0125, 0.0167, 0.125, 0.05],        │                 │
│  │  [0.0125, 0.0833, 0.1875, 0.1167]]     │                 │
│  └────────────────────────────────────────┘                 │
│                                                              │
│  1.3 应用模板                                                │
│  ┌────────────────────────────────────────┐                 │
│  │ "given document <document><unk>Invoice │                 │
│  │  <unk>Total: $500</document>, answer   │                 │
│  │  following question: What is the       │                 │
│  │  total amount?\n## answer:"            │                 │
│  └────────────────────────────────────────┘                 │
│                                                              │
│  1.4 生成嵌入并替换位置信息                                  │
│  ┌────────────────────────────────────────┐                 │
│  │ Text Embeddings (4096 dim)              │                 │
│  │ + Layout Embeddings (替换 <BOX>)        │                 │
│  │ → Final Embeddings (1, seq_len, 4096)  │                 │
│  └────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              Step 2: 维度投影                                │
│  Linear: 4096 → 768                                          │
│  Result: (1, seq_len, 768)                                   │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              Step 3: T5 编码器                               │
│  ┌────────────────────────────────────────┐                 │
│  │ T5 Encoder (223M params)                │                 │
│  │ - Self-attention over OCR sequence      │                 │
│  │ - Contextual understanding              │                 │
│  │ - Output: (1, seq_len, 768)             │                 │
│  └────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              Step 4: 提取固定特征                            │
│  Take first M=64 tokens                                      │
│  Output: (1, 64, 768)                                        │
│  ↓                                                           │
│  这 64 个向量包含了整个文档 OCR 信息的浓缩表示               │
└─────────────────────────────────────────────────────────────┘
```
"""