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


class OcrVQAOcrDataset(Dataset):
    """
    Wraps howard-hou/OCR-VQA.
    """

    def __init__(
        self,
        split: str,  # 'val' | 'test'
        ocr: EasyOcrInfer,
        seed: int = 42,
        max_image_size: int = 616,
    ):
        assert split in {"train", "validation", "test"}, "Test split not available in this dataset"
        self.max_image_size = max_image_size
    
        # Load config with images
        # Features (per the dataset card): question, answers, image_*
        # https://huggingface.co/datasets/howard-hou/OCR-VQA
        self.ds = load_dataset("howard-hou/OCR-VQA", split=split)

        self.ocr = ocr

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        row = self.ds[i]
        # row["image"] is a PIL Image; row["questions"] is List[str]; row["answers"] is List[str]
        img: Image.Image = row["image"].convert("RGB")

        # For limited CUDA environment, we have to resize the image
        img = resize_image_distortion_free(img, max_size=self.max_image_size)
        
        # Fuck it, just pick a random question if multiple are present
        random_idx = random.randint(0, len(row["questions"]) - 1)

        question: str = row["questions"][random_idx]
        answer: str = row["answers"][random_idx]

        ocr_res: OcrRes = self.ocr.infer(img)
        return {
            "image": img,
            "question": question,
            "answer": answer,
            "ocr_res": ocr_res,
        }
