"""
VaryOCR Dataset - 用于加载 vary_data 格式的纯 OCR 数据集

数据格式：
- JSON 文件包含数组，每个元素有 image, caption, question 字段
- image: 相对于图片根目录的路径，如 "61368200/102.jpg"
- caption: OCR 识别的文本结果（作为答案）
- question: 固定为 "OCR: "

优化特性：
- 支持加载预计算的 OCR 缓存，大幅加速训练
- 使用 scripts/precompute_ocr.py 预计算 OCR 结果
"""

import json
import os
import random
import hashlib
from typing import Dict, Any, List, Optional
from pathlib import Path
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from loguru import logger

# 允许加载截断的图片，避免训练中断
ImageFile.LOAD_TRUNCATED_IMAGES = True

from docvlm.data.ocr_infer import EasyOcrInfer
from docvlm.modalities.ocr import OcrRes, OcrFormat, ImageSize
from docvlm.utils.image_utils import resize_image_distortion_free


def get_ocr_cache_path(image_path: Path, cache_dir: Path) -> Path:
    """
    根据图片路径生成 OCR 缓存文件路径

    使用图片路径的 MD5 哈希值作为文件名，与 precompute_ocr.py 保持一致

    Args:
        image_path: 图片的完整路径
        cache_dir: OCR 缓存根目录

    Returns:
        缓存文件的路径
    """
    path_str = str(image_path)
    path_hash = hashlib.md5(path_str.encode()).hexdigest()
    return cache_dir / f"{path_hash}.json"


def load_ocr_cache(cache_path: Path) -> Optional[OcrRes]:
    """
    从缓存文件加载 OCR 结果

    Args:
        cache_path: 缓存文件路径

    Returns:
        OcrRes 对象，如果加载失败则返回 None
    """
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        ocr_items = [
            OcrFormat(text=item['text'], poly=item['poly'])
            for item in data['ocr_res']
        ]

        return OcrRes(
            ocr_res=ocr_items,
            img_size=ImageSize(w=data['img_size']['w'], h=data['img_size']['h'])
        )
    except Exception as e:
        logger.warning(f"Failed to load OCR cache from {cache_path}: {e}")
        return None


class VaryOcrDataset(Dataset):
    """
    加载 vary_data 格式的 OCR 数据集

    参数:
        json_path: JSON 文件路径
        image_root: 图片根目录
        ocr: OCR 推理引擎
        max_image_size: 图片最大尺寸
        filter_missing: 是否过滤掉不存在的图片
    """

    def __init__(
        self,
        json_path: str,
        image_root: str,
        ocr: EasyOcrInfer,
        max_image_size: int = 616,
        filter_missing: bool = True,
        ocr_cache_dir: Optional[str] = None,
    ):
        self.json_path = Path(json_path)
        self.image_root = Path(image_root)
        self.ocr = ocr
        self.max_image_size = max_image_size
        self.ocr_cache_dir = Path(ocr_cache_dir) if ocr_cache_dir else None

        # 加载 JSON 数据
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        logger.info(f"Loaded {len(raw_data)} samples from {json_path}")

        # 过滤不存在的图片
        if filter_missing:
            self.data = []
            missing_count = 0
            for item in raw_data:
                img_path = self.image_root / item['image']
                if img_path.exists():
                    self.data.append(item)
                else:
                    missing_count += 1

            if missing_count > 0:
                logger.warning(f"Filtered out {missing_count} samples with missing images")
            logger.info(f"Available samples: {len(self.data)}")
        else:
            self.data = raw_data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        item = self.data[i]

        # 加载图片
        img_path = self.image_root / item['image']
        img = Image.open(img_path).convert("RGB")

        # 调整图片大小
        img = resize_image_distortion_free(img, max_size=self.max_image_size)

        # 问题和答案
        question: str = item['question']  # "OCR: "
        answer: str = item['caption']     # OCR 文本结果

        # OCR 推理：优先使用缓存
        ocr_res: OcrRes = None
        if self.ocr_cache_dir:
            cache_path = get_ocr_cache_path(img_path, self.ocr_cache_dir)
            ocr_res = load_ocr_cache(cache_path)

        # 如果缓存不存在或加载失败，运行实时 OCR
        if ocr_res is None:
            ocr_res = self.ocr.infer(img)

        return {
            "image": img,
            "question": question,
            "answer": answer,
            "ocr_res": ocr_res,
        }


class VaryOcrCombinedDataset(Dataset):
    """
    合并中英文 vary_data 数据集

    参数:
        data_root: vary_data 根目录
        split: 'train' 或 'val'
        ocr: OCR 推理引擎
        max_image_size: 图片最大尺寸
        use_cn: 是否使用中文数据
        use_en: 是否使用英文数据
    """

    def __init__(
        self,
        data_root: str,
        split: str,
        ocr: EasyOcrInfer,
        max_image_size: int = 616,
        use_cn: bool = True,
        use_en: bool = True,
        ocr_cache_dir: Optional[str] = None,
    ):
        assert split in {"train", "val"}

        self.data_root = Path(data_root)
        self.ocr = ocr
        self.max_image_size = max_image_size
        self.ocr_cache_dir = Path(ocr_cache_dir) if ocr_cache_dir else None

        # 自动检测默认缓存目录
        if self.ocr_cache_dir is None:
            default_cache = self.data_root / "ocr_cache"
            if default_cache.exists():
                self.ocr_cache_dir = default_cache
                logger.info(f"Using default OCR cache directory: {default_cache}")

        if self.ocr_cache_dir:
            logger.info(f"OCR caching enabled: {self.ocr_cache_dir}")

        # 定义文件路径
        if split == "train":
            cn_json = self.data_root / "train_cn_18k.json"
            en_json = self.data_root / "train_en_18k.json"
        else:
            cn_json = self.data_root / "val_cn_2k.json"
            en_json = self.data_root / "val_en_2k.json"

        cn_image_root = self.data_root / "data" / "pdf_data" / "pdf_cn_30w"
        en_image_root = self.data_root / "data" / "pdf_data" / "pdf_en_30w"

        self.data = []

        # 加载中文数据
        if use_cn and cn_json.exists():
            with open(cn_json, 'r', encoding='utf-8') as f:
                cn_data = json.load(f)

            available_cn = 0
            for item in cn_data:
                img_path = cn_image_root / item['image']
                if img_path.exists():
                    self.data.append({
                        'item': item,
                        'image_root': cn_image_root,
                        'lang': 'cn'
                    })
                    available_cn += 1

            logger.info(f"Chinese {split}: {available_cn}/{len(cn_data)} samples available")

        # 加载英文数据
        if use_en and en_json.exists():
            with open(en_json, 'r', encoding='utf-8') as f:
                en_data = json.load(f)

            available_en = 0
            for item in en_data:
                img_path = en_image_root / item['image']
                if img_path.exists():
                    self.data.append({
                        'item': item,
                        'image_root': en_image_root,
                        'lang': 'en'
                    })
                    available_en += 1

            logger.info(f"English {split}: {available_en}/{len(en_data)} samples available")

        logger.info(f"Total {split} samples: {len(self.data)}")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        entry = self.data[i]
        item = entry['item']
        image_root = entry['image_root']

        # 加载图片（带错误处理）
        img_path = image_root / item['image']
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            # 如果图片损坏，随机选择另一个样本
            logger.warning(f"Failed to load image {img_path}: {e}, trying another sample")
            new_idx = random.randint(0, len(self.data) - 1)
            return self.__getitem__(new_idx)

        # 调整图片大小
        img = resize_image_distortion_free(img, max_size=self.max_image_size)

        # 问题和答案
        question: str = item['question']  # "OCR: "
        answer: str = item['caption']     # OCR 文本结果

        # OCR 推理：优先使用缓存
        ocr_res: OcrRes = None
        if self.ocr_cache_dir:
            cache_path = get_ocr_cache_path(img_path, self.ocr_cache_dir)
            ocr_res = load_ocr_cache(cache_path)

        # 如果缓存不存在或加载失败，运行实时 OCR
        if ocr_res is None:
            ocr_res = self.ocr.infer(img)

        return {
            "image": img,
            "question": question,
            "answer": answer,
            "ocr_res": ocr_res,
        }
