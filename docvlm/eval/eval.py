from loguru import logger
from pathlib import Path
from typing import Tuple
import torch
import typer
from tqdm import tqdm
from transformers import AutoProcessor
from torch.utils.data import DataLoader
from anls_star import anls_score

from docvlm.data.custom_dataset.docvqa import DocVQAOcrDataset
from docvlm.data.custom_dataset.infographic_vqa import InfographicVQAOcrDataset
from docvlm.data.custom_dataset.mp_doc_vqa import MPDocVQAVQAOcrDataset
from docvlm.data.ocr_infer import EasyOcrInfer
from docvlm.model.qwen_2_5_vl import Qwen_2_5_VL_Custom
from docvlm.train.collate_qwen_custom import QwenCustomDataCollator

app = typer.Typer()


def eval_model(
    model: Qwen_2_5_VL_Custom, dataloader: torch.utils.data.DataLoader
) -> Tuple[float, float]:
    model.eval()
    with torch.no_grad():

        scores_w_ocr, scores_wo_ocr = [], []

        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs = batch["inputs_prompt"].to(model.device)

            expected_ans = batch["answers"][0]

            try:
                res_w_ocr = model.autoregressive_forward(
                    inputs=inputs,
                    questions=batch["questions"],
                    ocr_res=batch["ocr_res"],
                )[0]
                res_wo_ocr = model.autoregressive_forward(
                    inputs=inputs,
                )[0]
            except:
                logger.warning("Generation failed, skipping this sample.")
                continue

            scores_w_ocr.append(anls_score(expected_ans, res_w_ocr))
            scores_wo_ocr.append(anls_score(expected_ans, res_wo_ocr))

    return sum(scores_w_ocr) / len(scores_w_ocr), sum(scores_wo_ocr) / len(
        scores_wo_ocr
    )


def run_evaluation(
    model: Qwen_2_5_VL_Custom,
    processor: AutoProcessor,
    dataset_class,
    split: str,
    train_ratio: float,
    ocr: EasyOcrInfer,
    seed: int,
    batch_size: int,
    num_workers: int,
):
    logger.info(f"Preparing {dataset_class.__name__} dataset...")
    eval_ds = dataset_class(split=split, ocr=ocr, train_ratio=train_ratio, seed=seed)
    collate = QwenCustomDataCollator(processor)
    test_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        persistent_workers=True,
    )

    logger.info(f"Starting evaluation on {len(eval_ds)} samples...")
    anls_w_ocr, anls_wo_ocr = eval_model(model, test_loader)
    logger.info(f"ANLS with OCR: {anls_w_ocr:.4f}")
    logger.info(f"ANLS without OCR: {anls_wo_ocr:.4f}")


@app.command()
def evaluate(
    checkpoint_path: Path = typer.Argument(..., help="Path to the model checkpoint"),
    datasets: list[str] = typer.Argument(
        ..., help="List of dataset names to evaluate on"
    ),
    split: str = typer.Option("val", help="Dataset split to evaluate on"),
    train_ratio: float = typer.Option(0.95, help="Training ratio for dataset split"),
    seed: int = typer.Option(42, help="Random seed for reproducibility"),
    batch_size: int = typer.Option(1, help="Batch size for evaluation"),
    num_workers: int = typer.Option(
        2, help="Number of worker processes for data loading"
    ),
):
    """
    Evaluate a Document VLM model on the DocVQA dataset.
    """
    model = Qwen_2_5_VL_Custom.load_from_checkpoint(checkpoint_path)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

    datasets_class_map = {
        "docvqa": DocVQAOcrDataset,
        "infographic_vqa": InfographicVQAOcrDataset,
        "mp_doc_vqa": MPDocVQAVQAOcrDataset,
    }
    
    ocr = EasyOcrInfer(langs=("en",), gpu_device=0, min_confidence=0.35)

    datasets_to_evaluate = []
    for dataset_name in datasets:
        if dataset_name in datasets_class_map:
            datasets_to_evaluate.append(datasets_class_map[dataset_name])
        else:
            logger.warning(
                f"Dataset {dataset_name} is not recognized and will be skipped."
            )

    for dataset_class in datasets_to_evaluate:
        logger.info(f"Evaluating on {dataset_class.__name__}...")
        run_evaluation(
            model,
            processor,
            dataset_class,
            split,
            ocr,
            train_ratio,
            seed,
            batch_size,
            num_workers,
        )


if __name__ == "__main__":
    app()
