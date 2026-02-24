from typing import Dict, Any, List
from PIL import Image
from torch.utils.data import Dataset
from datasets import load_dataset
import random
import multiprocessing
import torch
from docvlm.data.ocr_infer import EasyOcrInfer

from docvlm.modalities.ocr import OcrRes
from docvlm.utils.image_utils import resize_image_distortion_free

# Set the start method to 'spawn' for multiprocessing with CUDA
if torch.cuda.is_available():
    # Only set if not already set to avoid errors in subprocesses
    if multiprocessing.get_start_method(allow_none=True) != "spawn":
        multiprocessing.set_start_method("spawn", force=True)


def pick_canonical_answer(answers: List[str]) -> str:
    # The HF eval set often has multiple acceptable answers; train on a canonical one.
    # Simple heuristic: first non-empty trimmed answer
    for a in answers:
        a = a.strip()
        if a:
            return a
    return answers[0] if answers else ""


class DocVQAOcrDataset(Dataset):
    """
    Wraps lmms-lab/DocVQA (config='DocVQA'). We’ll create a local train/val split
    from the provided 'validation' split.
    Each item returns: question (str), answer (str), image (PIL), ocr_res (OcrRes or None).
    """

    def __init__(
        self,
        split: str,  # 'train' | 'val' | 'test'
        ocr: EasyOcrInfer,
        seed: int = 42,
        train_ratio: float = 0.95,  # take 95% of the provided 'validation' as train
        max_image_size: int = 616,
    ):
        assert split in {"train", "val", "test"}
        self.max_image_size = max_image_size
        # Load config with images
        # Features (per the dataset card): questionId, question, answers, image, data_split, ...
        # https://huggingface.co/datasets/lmms-lab/DocVQA
        raw_val = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
        raw_test = load_dataset("lmms-lab/DocVQA", "DocVQA", split="test")

        # Create a deterministic split for training from the validation pool
        n = len(raw_val)
        idxs = list(range(n))
        random.Random(seed).shuffle(idxs)
        cut = int(n * train_ratio)
        train_idxs, val_idxs = set(idxs[:cut]), set(idxs[cut:])

        if split == "train":
            self.ds = raw_val.select(sorted(list(train_idxs)))
        elif split == "val":
            self.ds = raw_val.select(sorted(list(val_idxs)))
        else:  # 'test'
            self.ds = raw_test

        self.ocr = ocr

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        row = self.ds[i]
        # row["image"] is a PIL Image; row["question"] is str; row["answers"] is list[str]
        img: Image.Image = row["image"].convert("RGB")

        # For limited CUDA environment, we have to resize the image
        img = resize_image_distortion_free(img, max_size=self.max_image_size)

        question: str = row["question"]
        answer: str = pick_canonical_answer(row.get("answers", []))

        ocr_res: OcrRes = self.ocr.infer(img)
        return {
            "image": img,
            "question": question,
            "answer": answer,
            "ocr_res": ocr_res,
        }
