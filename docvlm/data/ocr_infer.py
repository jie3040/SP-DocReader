from __future__ import annotations

from loguru import logger
from pathlib import Path
from typing import List, Sequence, Union, Optional, Tuple

import numpy as np
from PIL import Image
from pydantic import ValidationError

import easyocr
import torch

from docvlm.modalities.ocr import ImageSize, OcrFormat, OcrRes

class EasyOcrInfer:
    """
    EasyOCR inference with normalized output (OcrRes) + mandatory GPU.

    - Default languages: ['fr', 'en']
    - GPU: defaults to 'cuda:0' (configurable via gpu_device='cuda:1' or int 0/1/2...)
    - min_confidence: filters lines below the threshold (0.0 -> no filter)
    - model_dir: local directory for models (otherwise ~/.EasyOCR/model)

    Raises a RuntimeError if the GPU is not available.
    """

    def __init__(
        self,
        langs: Sequence[str] = ("fr", "en"),
        gpu_device: Union[str, int, None] = 0,  # None = CPU mode
        min_confidence: float = 0.0,
        model_dir: Optional[Union[str, Path]] = None,
        download_enabled: bool = True,
    ) -> None:
        # Check if we should use GPU or CPU
        use_gpu = gpu_device is not None
        if use_gpu and not torch.cuda.is_available():
            logger.warning("[EasyOcrInfer] Warning: GPU requested but unavailable. Falling back to CPU.")
            use_gpu = False
            device_str = "cpu"
        elif use_gpu:
            if isinstance(gpu_device, int):
                device_str = f"cuda:{gpu_device}"
            else:
                device_str = str(gpu_device)
        else:
            device_str = "cpu"

        model_storage_directory = str(model_dir) if model_dir is not None else None

        self._reader = easyocr.Reader(
            list(langs),
            gpu=device_str if use_gpu else False,
            model_storage_directory=model_storage_directory,
            download_enabled=download_enabled,
        )

        # Perform device sanity check only if using GPU
        if use_gpu and torch.cuda.device_count() < 1:
            raise RuntimeError("[EasyOcrInfer] No CUDA GPU detected but GPU mode requested.")

        self._device = device_str
        self._langs = tuple(langs)
        self._min_conf = float(min_confidence)

    def infer(
        self,
        image: Union[str, Path, Image.Image, np.ndarray, bytes],
        paragraph: bool = False,
        rotation_info: Optional[Sequence[int]] = None,
        decoder: str = "greedy",
        batch_size: int = 1,
        allowlist: Optional[str] = None,
        blocklist: Optional[str] = None,
    ) -> OcrRes:
        """
        Runs OCR on the image and returns OcrRes (AABB polygons with 8 integers).

        :param image: path, PIL.Image, numpy array (H,W,C) or bytes
        :param paragraph: group into paragraphs (EasyOCR)
        :param rotation_info: e.g. [90, 180, 270] to test multiple angles
        :param decoder: 'greedy' | 'beamsearch' | 'wordbeamsearch'
        :param batch_size: >1 = faster but more VRAM
        :param allowlist: limit to listed characters
        :param blocklist: exclude characters
        """
        np_img, (w, h) = _coerce_to_numpy_and_size(image)

        results = self._reader.readtext(
            np_img,
            detail=1,
            paragraph=paragraph,
            rotation_info=list(rotation_info) if rotation_info else None,
            decoder=decoder,
            batch_size=batch_size,
            allowlist=allowlist,
            blocklist=blocklist,
        )
        # results: List[ (bbox[[4x2]], text:str, conf:float) ]

        ocr_items: List[OcrFormat] = []
        for bbox, text, conf in results:
            if self._min_conf and (conf < self._min_conf):
                continue
            # bbox -> AABB -> poly (l,t,r,t,r,b,l,b) en int
            poly8 = _bbox_quad_to_poly8(bbox)
            ocr_items.append(OcrFormat(text=text, poly=poly8))

        if len(ocr_items) == 0:
            ocr_items.append(OcrFormat(text="No text found", poly=[0, 0, 0, 0, 0, 0, 0, 0]))

        try:
            return OcrRes(
                ocr_res=ocr_items,
                img_size=ImageSize(w=w, h=h),
            )
        except ValidationError as e:
            raise RuntimeError(f"[EasyOcrInfer] Validation Pydantic échouée: {e}") from e


def _coerce_to_numpy_and_size(
    image: Union[str, Path, Image.Image, np.ndarray, bytes]
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Convert image to numpy array (H,W,C, uint8) and get (w,h).
    """
    if isinstance(image, (str, Path)):
        pil = Image.open(str(image)).convert("RGB")
    elif isinstance(image, Image.Image):
        pil = image.convert("RGB")
    elif isinstance(image, bytes):
        from io import BytesIO

        pil = Image.open(BytesIO(image)).convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            # RGBA -> RGB
            arr = arr[:, :, :3]
        pil = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    w, h = pil.size
    return np.array(pil), (w, h)


def _bbox_quad_to_poly8(bbox_quad: Sequence[Sequence[float]]) -> List[int]:
    """
    EasyOCR returns a quadrilateral: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    We convert it to an axis-aligned bounding box (AABB) -> 8 points (l,t,r,t,r,b,l,b)
    """
    xs = [float(p[0]) for p in bbox_quad]
    ys = [float(p[1]) for p in bbox_quad]
    l, r = min(xs), max(xs)
    t, b = min(ys), max(ys)
    poly = [l, t, r, t, r, b, l, b]
    # Round and cast to int
    return [int(round(v)) for v in poly]


if __name__ == "__main__":
    inferer = EasyOcrInfer(langs=("fr", "en"), gpu_device=0, min_confidence=0.35)
    debug_img = Image.open("debug.png").convert("RGB")
    out = inferer.infer(debug_img, paragraph=False, decoder="greedy")
    # out is an OcrRes ; to serialize to dict/JSON :
    logger.info(out.model_dump())