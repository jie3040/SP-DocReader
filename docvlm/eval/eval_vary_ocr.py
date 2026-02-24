"""
VaryOCR 数据集评估脚本

使用方法:
    python -m docvlm.eval.eval_vary_ocr /path/to/checkpoint.ckpt
"""

import os
from pathlib import Path

# ========== 数据盘路径 ==========
DATA_DISK = Path("/root/autodl-tmp")

# ========== 创建必要的目录 ==========
(DATA_DISK / ".cache/huggingface").mkdir(parents=True, exist_ok=True)
(DATA_DISK / ".cache/torch").mkdir(parents=True, exist_ok=True)

# ========== 环境变量设置（必须在导入其他库之前）==========
os.environ['HF_HOME'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/huggingface'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/torch'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from pathlib import Path
from typing import Tuple, List
import json
import re

import torch
import typer
from tqdm import tqdm
from transformers import AutoProcessor
from torch.utils.data import DataLoader
from loguru import logger
from Levenshtein import distance as levenshtein_distance
from collections import Counter

from docvlm.data.custom_dataset.vary_ocr import VaryOcrCombinedDataset
from docvlm.data.ocr_infer import EasyOcrInfer
from docvlm.model.qwen_2_5_vl_integrated_bs_large import Qwen_2_5_VL_Custom
from docvlm.train.collate_qwen_custom import QwenCustomDataCollator


app = typer.Typer()


# ========== 文本预处理函数 ==========

def normalize_text_basic(text: str) -> str:
    """基础文本标准化：去除首尾空白、多余空格、转小写"""
    text = text.strip()
    text = ' '.join(text.split())  # 合并多个空格
    return text.lower()


def normalize_text_enhanced(text: str) -> str:
    """
    增强文本标准化：
    1. 移除 <lb> 标签（替换为空格）
    2. 移除特殊字符（软连字符等）
    3. 统一空格
    4. 转小写
    5. 移除标点符号
    """
    # 1. 移除 <lb> 标签
    text = re.sub(r'<lb>', ' ', text)

    # 2. 移除特殊字符
    text = text.replace('\xad', '')  # 软连字符
    text = text.replace('\u200b', '')  # 零宽空格
    text = text.replace('\ufeff', '')  # BOM

    # 3. 统一引号
    text = re.sub(r'[''`]', "'", text)
    text = re.sub(r'[""„]', '"', text)

    # 4. 统一破折号
    text = re.sub(r'[—–−]', '-', text)

    # 5. 移除标点符号（保留中文字符、英文字母、数字、空格）
    # 对于中文：保留 \u4e00-\u9fff
    # 对于英文：保留 a-zA-Z0-9
    text = re.sub(r'[^\u4e00-\u9fff\w\s]', ' ', text)

    # 6. 统一空格并转小写
    text = ' '.join(text.split())
    text = text.lower()

    return text


def normalize_text(text: str, mode: str = "basic") -> str:
    """文本标准化：根据 mode 选择预处理策略"""
    if mode == "enhanced":
        return normalize_text_enhanced(text)
    else:
        return normalize_text_basic(text)


def calculate_anls(pred: str, target: str, threshold: float = 0.5, mode: str = "basic") -> float:
    """
    计算 ANLS (Average Normalized Levenshtein Similarity) 分数

    Args:
        pred: 预测文本
        target: 目标文本
        threshold: 阈值，低于此值时分数为0（设为0则不截断）
        mode: 预处理模式 ("basic" 或 "enhanced")

    Returns:
        ANLS 分数 (0-1)
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    if len(target_norm) == 0 and len(pred_norm) == 0:
        return 1.0
    if len(target_norm) == 0 or len(pred_norm) == 0:
        return 0.0

    edit_dist = levenshtein_distance(pred_norm, target_norm)
    max_len = max(len(pred_norm), len(target_norm))
    nls = 1 - edit_dist / max_len

    if nls < threshold:
        return 0.0
    return nls


def calculate_exact_match(pred: str, target: str, mode: str = "basic") -> float:
    """精确匹配（标准化后）"""
    return 1.0 if normalize_text(pred, mode) == normalize_text(target, mode) else 0.0


def calculate_char_accuracy(pred: str, target: str, mode: str = "basic") -> float:
    """字符级准确率"""
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    if len(target_norm) == 0:
        return 1.0 if len(pred_norm) == 0 else 0.0

    correct = 0
    min_len = min(len(pred_norm), len(target_norm))
    for i in range(min_len):
        if pred_norm[i] == target_norm[i]:
            correct += 1

    return correct / len(target_norm)


def calculate_cer(pred: str, target: str, mode: str = "basic") -> float:
    """
    计算 CER (Character Error Rate)
    CER = edit_distance / len(target)

    Returns:
        CER 值 (0-1+, 越小越好，可能大于1)
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    if len(target_norm) == 0:
        return 0.0 if len(pred_norm) == 0 else 1.0

    edit_dist = levenshtein_distance(pred_norm, target_norm)
    return edit_dist / len(target_norm)


def calculate_wer(pred: str, target: str, mode: str = "basic") -> float:
    """
    计算 WER (Word Error Rate)
    WER = word_edit_distance / num_target_words

    Returns:
        WER 值 (0-1+, 越小越好，可能大于1)
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    pred_words = pred_norm.split()
    target_words = target_norm.split()

    if len(target_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0

    # 使用动态规划计算词级编辑距离
    m, n = len(pred_words), len(target_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i-1] == target_words[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1

    return dp[m][n] / len(target_words)


def calculate_token_f1(pred: str, target: str, mode: str = "basic") -> dict:
    """
    计算 Token F1 (基于词的 Precision/Recall/F1)

    Returns:
        dict: {"precision": float, "recall": float, "f1": float}
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    pred_tokens = pred_norm.split()
    target_tokens = target_norm.split()

    if len(pred_tokens) == 0 and len(target_tokens) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if len(pred_tokens) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if len(target_tokens) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counter = Counter(pred_tokens)
    target_counter = Counter(target_tokens)

    # 计算交集 (取每个词的最小出现次数)
    common = sum((pred_counter & target_counter).values())

    precision = common / len(pred_tokens)
    recall = common / len(target_tokens)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def calculate_bleu(pred: str, target: str, mode: str = "basic", max_n: int = 4) -> float:
    """
    计算 BLEU 分数 (简化版 BLEU-4)

    Args:
        max_n: 最大 n-gram 阶数 (默认4)

    Returns:
        BLEU 分数 (0-1)
    """
    import math

    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    pred_tokens = pred_norm.split()
    target_tokens = target_norm.split()

    if len(pred_tokens) == 0:
        return 0.0
    if len(target_tokens) == 0:
        return 0.0

    # 计算各阶 n-gram 精度
    precisions = []
    for n in range(1, max_n + 1):
        if len(pred_tokens) < n or len(target_tokens) < n:
            precisions.append(0.0)
            continue

        # 生成 n-gram
        pred_ngrams = Counter([tuple(pred_tokens[i:i+n]) for i in range(len(pred_tokens) - n + 1)])
        target_ngrams = Counter([tuple(target_tokens[i:i+n]) for i in range(len(target_tokens) - n + 1)])

        # 计算 clipped count
        common = sum((pred_ngrams & target_ngrams).values())
        total = sum(pred_ngrams.values())

        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(common / total)

    # 处理零精度情况
    if any(p == 0 for p in precisions):
        return 0.0

    # 计算几何平均
    log_precision = sum(math.log(p) for p in precisions) / len(precisions)

    # 计算 brevity penalty
    if len(pred_tokens) >= len(target_tokens):
        bp = 1.0
    else:
        bp = math.exp(1 - len(target_tokens) / len(pred_tokens))

    return bp * math.exp(log_precision)


def calculate_rouge_l(pred: str, target: str, mode: str = "basic") -> dict:
    """
    计算 ROUGE-L (基于最长公共子序列)

    Returns:
        dict: {"precision": float, "recall": float, "f1": float}
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    pred_tokens = pred_norm.split()
    target_tokens = target_norm.split()

    if len(pred_tokens) == 0 and len(target_tokens) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if len(pred_tokens) == 0 or len(target_tokens) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # 计算 LCS 长度
    m, n = len(pred_tokens), len(target_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i-1] == target_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs_len = dp[m][n]

    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(target_tokens)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def calculate_length_ratio(pred: str, target: str, mode: str = "basic") -> float:
    """
    计算长度比率 (预测长度 / 目标长度)

    Returns:
        长度比率 (1.0 表示长度匹配)
    """
    pred_norm = normalize_text(pred, mode)
    target_norm = normalize_text(target, mode)

    if len(target_norm) == 0:
        return 1.0 if len(pred_norm) == 0 else float('inf')

    return len(pred_norm) / len(target_norm)


def eval_model(
    model: Qwen_2_5_VL_Custom,
    dataloader: DataLoader,
    max_samples: int = None,
    save_predictions: Path = None,
    threshold: float = 0.5,
    normalize_mode: str = "basic",
) -> dict:
    """
    评估模型

    Args:
        model: 模型
        dataloader: 数据加载器
        max_samples: 最大评估样本数（None表示评估全部）
        save_predictions: 保存预测结果的路径
        threshold: ANLS 阈值（0.0 表示不截断）
        normalize_mode: 预处理模式 ("basic" 或 "enhanced")

    Returns:
        评估指标字典
    """
    model.eval()
    device = next(model.parameters()).device

    # 原有指标
    anls_scores_w_ocr = []
    anls_scores_wo_ocr = []
    em_scores_w_ocr = []
    em_scores_wo_ocr = []
    char_acc_w_ocr = []
    char_acc_wo_ocr = []

    # 新增指标
    cer_scores_w_ocr = []
    cer_scores_wo_ocr = []
    wer_scores_w_ocr = []
    wer_scores_wo_ocr = []
    token_f1_w_ocr = []
    token_f1_wo_ocr = []
    bleu_scores_w_ocr = []
    bleu_scores_wo_ocr = []
    rouge_l_f1_w_ocr = []
    rouge_l_f1_wo_ocr = []
    length_ratio_w_ocr = []
    length_ratio_wo_ocr = []

    predictions = []

    total_samples = len(dataloader)
    if max_samples:
        total_samples = min(total_samples, max_samples)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating", total=total_samples)):
            if max_samples and batch_idx >= max_samples:
                break

            inputs = batch["inputs_prompt"].to(device)
            expected_ans = batch["answers"][0]
            question = batch["questions"][0]

            try:
                # 使用 OCR 模态
                res_w_ocr = model.autoregressive_forward(
                    inputs=inputs,
                    questions=batch["questions"],
                    ocr_res=batch["ocr_res"],
                )[0]

                # 不使用 OCR 模态
                res_wo_ocr = model.autoregressive_forward(
                    inputs=inputs,
                )[0]

            except Exception as e:
                logger.warning(f"Generation failed at sample {batch_idx}: {e}")
                continue

            # 计算指标（使用指定的 threshold 和 mode）
            # 原有指标
            anls_w = calculate_anls(res_w_ocr, expected_ans, threshold=threshold, mode=normalize_mode)
            anls_wo = calculate_anls(res_wo_ocr, expected_ans, threshold=threshold, mode=normalize_mode)
            em_w = calculate_exact_match(res_w_ocr, expected_ans, mode=normalize_mode)
            em_wo = calculate_exact_match(res_wo_ocr, expected_ans, mode=normalize_mode)
            char_w = calculate_char_accuracy(res_w_ocr, expected_ans, mode=normalize_mode)
            char_wo = calculate_char_accuracy(res_wo_ocr, expected_ans, mode=normalize_mode)

            # 新增指标
            cer_w = calculate_cer(res_w_ocr, expected_ans, mode=normalize_mode)
            cer_wo = calculate_cer(res_wo_ocr, expected_ans, mode=normalize_mode)
            wer_w = calculate_wer(res_w_ocr, expected_ans, mode=normalize_mode)
            wer_wo = calculate_wer(res_wo_ocr, expected_ans, mode=normalize_mode)
            token_f1_w = calculate_token_f1(res_w_ocr, expected_ans, mode=normalize_mode)
            token_f1_wo = calculate_token_f1(res_wo_ocr, expected_ans, mode=normalize_mode)
            bleu_w = calculate_bleu(res_w_ocr, expected_ans, mode=normalize_mode)
            bleu_wo = calculate_bleu(res_wo_ocr, expected_ans, mode=normalize_mode)
            rouge_l_w = calculate_rouge_l(res_w_ocr, expected_ans, mode=normalize_mode)
            rouge_l_wo = calculate_rouge_l(res_wo_ocr, expected_ans, mode=normalize_mode)
            len_ratio_w = calculate_length_ratio(res_w_ocr, expected_ans, mode=normalize_mode)
            len_ratio_wo = calculate_length_ratio(res_wo_ocr, expected_ans, mode=normalize_mode)

            # 累积原有指标
            anls_scores_w_ocr.append(anls_w)
            anls_scores_wo_ocr.append(anls_wo)
            em_scores_w_ocr.append(em_w)
            em_scores_wo_ocr.append(em_wo)
            char_acc_w_ocr.append(char_w)
            char_acc_wo_ocr.append(char_wo)

            # 累积新增指标
            cer_scores_w_ocr.append(cer_w)
            cer_scores_wo_ocr.append(cer_wo)
            wer_scores_w_ocr.append(wer_w)
            wer_scores_wo_ocr.append(wer_wo)
            token_f1_w_ocr.append(token_f1_w["f1"])
            token_f1_wo_ocr.append(token_f1_wo["f1"])
            bleu_scores_w_ocr.append(bleu_w)
            bleu_scores_wo_ocr.append(bleu_wo)
            rouge_l_f1_w_ocr.append(rouge_l_w["f1"])
            rouge_l_f1_wo_ocr.append(rouge_l_wo["f1"])
            length_ratio_w_ocr.append(len_ratio_w)
            length_ratio_wo_ocr.append(len_ratio_wo)

            # 保存预测结果
            predictions.append({
                "idx": batch_idx,
                "question": question,
                "expected": expected_ans[:200] + "..." if len(expected_ans) > 200 else expected_ans,
                "pred_w_ocr": res_w_ocr[:200] + "..." if len(res_w_ocr) > 200 else res_w_ocr,
                "pred_wo_ocr": res_wo_ocr[:200] + "..." if len(res_wo_ocr) > 200 else res_wo_ocr,
                "metrics_w_ocr": {
                    "anls": anls_w,
                    "cer": cer_w,
                    "wer": wer_w,
                    "token_f1": token_f1_w["f1"],
                    "bleu": bleu_w,
                    "rouge_l": rouge_l_w["f1"],
                    "length_ratio": len_ratio_w,
                },
                "metrics_wo_ocr": {
                    "anls": anls_wo,
                    "cer": cer_wo,
                    "wer": wer_wo,
                    "token_f1": token_f1_wo["f1"],
                    "bleu": bleu_wo,
                    "rouge_l": rouge_l_wo["f1"],
                    "length_ratio": len_ratio_wo,
                },
            })

            # 每100个样本打印一次进度
            if (batch_idx + 1) % 100 == 0:
                avg_anls_w = sum(anls_scores_w_ocr) / len(anls_scores_w_ocr)
                avg_anls_wo = sum(anls_scores_wo_ocr) / len(anls_scores_wo_ocr)
                logger.info(f"Progress: {batch_idx + 1}/{total_samples} | "
                           f"ANLS w/ OCR: {avg_anls_w:.4f} | ANLS w/o OCR: {avg_anls_wo:.4f}")

    # 计算平均指标
    n = len(anls_scores_w_ocr)
    if n == 0:
        logger.error("No samples were evaluated!")
        return {}

    results = {
        "num_samples": n,
        # ANLS
        "anls_w_ocr": sum(anls_scores_w_ocr) / n,
        "anls_wo_ocr": sum(anls_scores_wo_ocr) / n,
        # Exact Match
        "exact_match_w_ocr": sum(em_scores_w_ocr) / n,
        "exact_match_wo_ocr": sum(em_scores_wo_ocr) / n,
        # Character Accuracy
        "char_accuracy_w_ocr": sum(char_acc_w_ocr) / n,
        "char_accuracy_wo_ocr": sum(char_acc_wo_ocr) / n,
        # CER (越小越好)
        "cer_w_ocr": sum(cer_scores_w_ocr) / n,
        "cer_wo_ocr": sum(cer_scores_wo_ocr) / n,
        # WER (越小越好)
        "wer_w_ocr": sum(wer_scores_w_ocr) / n,
        "wer_wo_ocr": sum(wer_scores_wo_ocr) / n,
        # Token F1
        "token_f1_w_ocr": sum(token_f1_w_ocr) / n,
        "token_f1_wo_ocr": sum(token_f1_wo_ocr) / n,
        # BLEU-4
        "bleu4_w_ocr": sum(bleu_scores_w_ocr) / n,
        "bleu4_wo_ocr": sum(bleu_scores_wo_ocr) / n,
        # ROUGE-L F1
        "rouge_l_w_ocr": sum(rouge_l_f1_w_ocr) / n,
        "rouge_l_wo_ocr": sum(rouge_l_f1_wo_ocr) / n,
        # Length Ratio
        "length_ratio_w_ocr": sum(length_ratio_w_ocr) / n,
        "length_ratio_wo_ocr": sum(length_ratio_wo_ocr) / n,
    }

    # 计算 OCR 模态带来的提升
    results["anls_improvement"] = results["anls_w_ocr"] - results["anls_wo_ocr"]
    results["em_improvement"] = results["exact_match_w_ocr"] - results["exact_match_wo_ocr"]
    results["cer_improvement"] = results["cer_wo_ocr"] - results["cer_w_ocr"]  # CER: 越小越好，所以 wo - w
    results["wer_improvement"] = results["wer_wo_ocr"] - results["wer_w_ocr"]
    results["token_f1_improvement"] = results["token_f1_w_ocr"] - results["token_f1_wo_ocr"]
    results["bleu4_improvement"] = results["bleu4_w_ocr"] - results["bleu4_wo_ocr"]
    results["rouge_l_improvement"] = results["rouge_l_w_ocr"] - results["rouge_l_wo_ocr"]

    # 保存预测结果
    if save_predictions:
        save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with open(save_predictions, 'w', encoding='utf-8') as f:
            json.dump({
                "results": results,
                "predictions": predictions
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Predictions saved to: {save_predictions}")

    return results


@app.command()
def evaluate(
    checkpoint_path: Path = typer.Argument(..., help="Path to the model checkpoint (.ckpt)"),
    data_root: Path = typer.Option(
        "/root/autodl-tmp/vary_data",
        help="Path to vary_data root directory"
    ),
    split: str = typer.Option("val", help="Dataset split: train or val"),
    lang: str = typer.Option("en", help="Language to evaluate: 'en', 'cn', or 'both'"),
    max_samples: int = typer.Option(None, help="Max samples to evaluate (None for all)"),
    max_image_size: int = typer.Option(448, help="Max image size"),
    save_predictions: Path = typer.Option(None, help="Path to save predictions JSON"),
    threshold: float = typer.Option(0.0, help="ANLS threshold (0.0 = no cutoff, 0.5 = standard)"),
    normalize_mode: str = typer.Option("enhanced", help="Text normalization mode: 'basic' or 'enhanced'"),
):
    """
    在 VaryOCR 数据集上评估 DocVLM 模型

    支持分别评估中文(cn)、英文(en)或两者(both)

    预处理模式:
    - basic: 只做空格合并和小写转换
    - enhanced: 移除<lb>标签、特殊字符、标点符号等
    """
    logger.info("=" * 80)
    logger.info("VaryOCR Evaluation")
    logger.info("=" * 80)

    # 检查 checkpoint 文件
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        raise typer.Exit(1)

    # 验证语言参数
    if lang not in ("en", "cn", "both"):
        logger.error(f"Invalid language: {lang}. Must be 'en', 'cn', or 'both'")
        raise typer.Exit(1)

    # 验证 normalize_mode 参数
    if normalize_mode not in ("basic", "enhanced"):
        logger.error(f"Invalid normalize_mode: {normalize_mode}. Must be 'basic' or 'enhanced'")
        raise typer.Exit(1)

    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Data root: {data_root}")
    logger.info(f"Split: {split}")
    logger.info(f"Language: {lang}")
    logger.info(f"Max samples: {max_samples or 'all'}")
    logger.info(f"Max image size: {max_image_size}")
    logger.info(f"ANLS threshold: {threshold}")
    logger.info(f"Normalize mode: {normalize_mode}")

    # 加载模型
    logger.info("\nLoading model from checkpoint...")
    model = Qwen_2_5_VL_Custom.load_from_checkpoint(
        checkpoint_path,
        map_location="cuda" if torch.cuda.is_available() else "cpu",
        max_new_tokens=1024,  # ✅ 覆盖 checkpoint 中的 128，支持长文本生成
    )
    logger.info(f"✅ max_new_tokens set to: {model.max_new_tokens}")
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()
        logger.info(f"Model loaded on GPU: {torch.cuda.get_device_name()}")
    else:
        logger.info("Model loaded on CPU")

    # 初始化处理器
    logger.info("\nLoading processor...")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

    # 确定要评估的语言
    if lang == "both":
        langs_to_eval = ["en", "cn"]
    else:
        langs_to_eval = [lang]

    all_results = {}

    for eval_lang in langs_to_eval:
        logger.info("\n" + "=" * 80)
        logger.info(f"Evaluating {eval_lang.upper()} Dataset")
        logger.info("=" * 80)

        # 初始化 OCR（根据语言选择）
        logger.info(f"Initializing OCR engine for {eval_lang.upper()}...")
        if eval_lang == "cn":
            ocr = EasyOcrInfer(langs=("ch_sim", "en"), gpu_device=0, min_confidence=0.35)
            use_cn, use_en = True, False
        else:
            ocr = EasyOcrInfer(langs=("en",), gpu_device=0, min_confidence=0.35)
            use_cn, use_en = False, True

        # 加载数据集
        logger.info(f"Loading VaryOCR {split} dataset ({eval_lang.upper()})...")
        dataset = VaryOcrCombinedDataset(
            data_root=str(data_root),
            split=split,
            ocr=ocr,
            max_image_size=max_image_size,
            use_cn=use_cn,
            use_en=use_en,
        )
        logger.info(f"Dataset size: {len(dataset)} samples")

        # 创建 DataLoader
        collate = QwenCustomDataCollator(processor)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )

        # 确定保存路径
        if save_predictions:
            pred_path = save_predictions.parent / f"{save_predictions.stem}_{eval_lang}{save_predictions.suffix}"
        else:
            pred_path = None

        # 运行评估
        logger.info("\nStarting Evaluation...")
        results = eval_model(
            model=model,
            dataloader=dataloader,
            max_samples=max_samples,
            save_predictions=pred_path,
            threshold=threshold,
            normalize_mode=normalize_mode,
        )

        all_results[eval_lang] = results

        # 打印结果
        logger.info("\n" + "-" * 75)
        logger.info(f"Results for {eval_lang.upper()}")
        logger.info("-" * 75)
        logger.info(f"Samples evaluated: {results['num_samples']}")
        logger.info("")
        logger.info(f"{'Metric':<26} | {'w/ OCR':>9} | {'w/o OCR':>9} | {'Improvement':>11}")
        logger.info("-" * 75)
        logger.info(f"{'ANLS':<26} | {results['anls_w_ocr']:>9.4f} | {results['anls_wo_ocr']:>9.4f} | {results['anls_improvement']:>+11.4f}")
        logger.info(f"{'Exact Match':<26} | {results['exact_match_w_ocr']:>9.4f} | {results['exact_match_wo_ocr']:>9.4f} | {results['em_improvement']:>+11.4f}")
        logger.info(f"{'Char Accuracy':<26} | {results['char_accuracy_w_ocr']:>9.4f} | {results['char_accuracy_wo_ocr']:>9.4f} | {'':>11}")
        logger.info(f"{'CER (lower=better)':<26} | {results['cer_w_ocr']:>9.4f} | {results['cer_wo_ocr']:>9.4f} | {results['cer_improvement']:>+11.4f}")
        logger.info(f"{'WER (lower=better)':<26} | {results['wer_w_ocr']:>9.4f} | {results['wer_wo_ocr']:>9.4f} | {results['wer_improvement']:>+11.4f}")
        logger.info(f"{'Token F1':<26} | {results['token_f1_w_ocr']:>9.4f} | {results['token_f1_wo_ocr']:>9.4f} | {results['token_f1_improvement']:>+11.4f}")
        logger.info(f"{'BLEU-4':<26} | {results['bleu4_w_ocr']:>9.4f} | {results['bleu4_wo_ocr']:>9.4f} | {results['bleu4_improvement']:>+11.4f}")
        logger.info(f"{'ROUGE-L F1':<26} | {results['rouge_l_w_ocr']:>9.4f} | {results['rouge_l_wo_ocr']:>9.4f} | {results['rouge_l_improvement']:>+11.4f}")
        logger.info(f"{'Length Ratio':<26} | {results['length_ratio_w_ocr']:>9.4f} | {results['length_ratio_wo_ocr']:>9.4f} | {'':>11}")

        if results['anls_improvement'] > 0:
            logger.info(f"\nOCR modality improved ANLS by {results['anls_improvement']:.4f} ({results['anls_improvement']/max(results['anls_wo_ocr'], 0.001)*100:.1f}%)")
        else:
            logger.info(f"\nOCR modality did not improve ANLS (diff: {results['anls_improvement']:.4f})")

    # 如果评估了两种语言，打印汇总
    if len(langs_to_eval) == 2:
        logger.info("\n" + "=" * 80)
        logger.info("SUMMARY: CN vs EN Comparison (w/ OCR)")
        logger.info("=" * 80)
        logger.info("")
        logger.info(f"{'Metric':<26} | {'EN':>9} | {'CN':>9}")
        logger.info("-" * 55)
        logger.info(f"{'Samples':<26} | {all_results['en']['num_samples']:>9} | {all_results['cn']['num_samples']:>9}")
        for key, label in [
            ("anls_w_ocr", "ANLS"),
            ("exact_match_w_ocr", "Exact Match"),
            ("char_accuracy_w_ocr", "Char Accuracy"),
            ("cer_w_ocr", "CER"),
            ("wer_w_ocr", "WER"),
            ("token_f1_w_ocr", "Token F1"),
            ("bleu4_w_ocr", "BLEU-4"),
            ("rouge_l_w_ocr", "ROUGE-L F1"),
            ("length_ratio_w_ocr", "Length Ratio"),
        ]:
            logger.info(f"{label:<26} | {all_results['en'][key]:>9.4f} | {all_results['cn'][key]:>9.4f}")

    logger.info("\n" + "=" * 80)
    logger.info("Evaluation Complete")
    logger.info("=" * 80)

    return all_results


if __name__ == "__main__":
    app()
