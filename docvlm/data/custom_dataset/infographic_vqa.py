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


class InfographicVQAOcrDataset(Dataset):
    """
    Wraps lvidore/infovqa_train.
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
        assert split in {"train", "val"}, "Test split not available in this dataset"
        self.max_image_size = max_image_size
        # Load config with images
        # Features (per the dataset card): query, answer, image, ...
        # https://huggingface.co/datasets/vidore/infovqa_train
        raw_data = load_dataset("vidore/infovqa_train", split="train")

        # Create a deterministic split for training from the validation pool
        n = len(raw_data)
        idxs = list(range(n))
        random.Random(seed).shuffle(idxs)
        cut = int(n * train_ratio)
        train_idxs, val_idxs = set(idxs[:cut]), set(idxs[cut:])

        if split == "train":
            self.ds = raw_data.select(sorted(list(train_idxs)))
        elif split == "val":
            self.ds = raw_data.select(sorted(list(val_idxs)))
        else:
            raise ValueError("Test split not available in this dataset")

        self.ocr = ocr

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        row = self.ds[i]
        # row["image"] is a PIL Image; row["query"] is str; row["answer"] is str
        img: Image.Image = row["image"].convert("RGB")

        # For limited CUDA environment, we have to resize the image
        img = resize_image_distortion_free(img, max_size=self.max_image_size)

        question: str = row["query"]
        answer: str = row["answer"]

        ocr_res: OcrRes = self.ocr.infer(img)
        return {
            "image": img,
            "question": question,
            "answer": answer,
            "ocr_res": ocr_res,
        }
