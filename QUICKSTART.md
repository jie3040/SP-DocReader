# Quick Start Guide

## Prerequisites

- Python 3.9+
- CUDA 11.8+ (for GPU support)
- 48GB+ GPU memory (for SP-DR training)
- 24GB+ GPU memory (for SFT training)

## Installation

### 1. Clone Repository

```bash
git clone <repository-url>
cd SP-DocReader
```

### 2. Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### 3. Download Base Model

The base model (Qwen3-VL-4B) will be automatically downloaded on first use.
To pre-download:

```bash
python -c "from transformers import AutoProcessor; AutoProcessor.from_pretrained('Qwen/Qwen3-VL-4B')"
```

### 4. Prepare Data

Place your Vary dataset in the following structure:

```
/path/to/vary_data/
├── train_en_18k.json
├── train_cn_18k.json
├── val_en_2k.json
├── val_cn_2k.json
└── data/
    └── pdf_data/
        ├── pdf_en_30w/
        └── pdf_cn_30w/
```

## Training

### Option 1: SFT Training (Recommended First Step)

Train a supervised fine-tuned model first:

```bash
# Single GPU
bash scripts/train/run_sft_training.sh

# Or with custom config
python scripts/train/train_sft.py --config configs/sft_config.yaml
```

**Expected time**: ~12-16 hours for 4 epochs on A40

### Option 2: SP-DR Training

After SFT training, run SP-DR training:

```bash
# Single GPU (48GB)
bash scripts/train/run_spdr_single_gpu.sh

# Dual GPU (2x24GB or 2x48GB)
bash scripts/train/run_spdr_dual_gpu.sh

# Or with custom config
python scripts/train/train_spdr_single_gpu.py --config configs/spdr_config.yaml
```

**Expected time**: ~3-4 hours per iteration on A40

## Evaluation

### Evaluate Trained Model

```bash
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --data_path /path/to/vary_data \
    --output_dir ./eval_results
```

### Compare Models

```bash
# Compare SFT vs SP-DR
python scripts/eval/compare_results.py \
    --result1 ./eval_sft/metrics.json \
    --result2 ./eval_spdr/metrics.json
```

## Monitoring

### TensorBoard

```bash
tensorboard --logdir runs/
```

Open http://localhost:6006 in your browser.

### Memory Usage

```bash
# Monitor GPU memory
watch -n 1 nvidia-smi

# Or use custom monitor
python scripts/utils/monitor_memory.py
```

## Configuration

### Key Parameters

Edit `configs/spdr_config.yaml`:

```yaml
# Adjust GFL lambda (0.0-1.0)
loss:
  gfl_lambda: 0.3

# Adjust batch size based on GPU memory
data:
  batch_size: 1
  accumulate_grad_batches: 32

# Adjust generation length
generation:
  max_new_tokens: 1024
```

## Troubleshooting

### Out of Memory

1. Reduce batch size to 1
2. Increase gradient accumulation
3. Reduce max_new_tokens to 768
4. Enable gradient checkpointing

See [Memory Optimization Guide](docs/MEMORY_OPTIMIZATION.md) for details.

### Slow Training

1. Increase batch size if memory allows
2. Use multiple GPUs
3. Reduce num_workers if CPU is bottleneck

### Model Not Improving

1. Check learning rate (try 5e-5 to 1e-4)
2. Adjust GFL lambda (try 0.1 to 0.5)
3. Verify data loading is correct
4. Check TensorBoard for loss curves

## Expected Results

### SFT Training (4 epochs)

- **English**: CER ~10-12%, NED ~88-90%
- **Chinese**: CER ~8-10%, NED ~90-92%

### SP-DR Training (5 iterations)

- **Iteration 1**: Baseline (SFT performance)
- **Iteration 2-3**: Gradual improvement
- **Iteration 4-5**: Best performance
- **Expected improvement**: 1-2% CER reduction

## Next Steps

1. **Read Documentation**
   - [SP-DR Training Guide](docs/SPDR_TRAINING_GUIDE.md)
   - [Loss Functions Explained](docs/LOSS_FUNCTIONS.md)
   - [Evaluation Guide](docs/EVALUATION_GUIDE.md)

2. **Experiment with Hyperparameters**
   - Try different GFL lambda values
   - Adjust learning rates
   - Experiment with batch sizes

3. **Analyze Results**
   - Use error analysis tools
   - Visualize predictions
   - Compare with baselines

## Common Commands

```bash
# Train SFT model
bash scripts/train/run_sft_training.sh

# Train SP-DR model (iteration 1)
bash scripts/train/run_spdr_single_gpu.sh

# Evaluate model
python scripts/eval/evaluate.py --checkpoint_path /path/to/model.ckpt

# Monitor training
tensorboard --logdir runs/

# Check GPU usage
nvidia-smi

# View logs
tail -f train_spdr.log
```

## Support

For issues and questions:
- Check [TODO.md](TODO.md) for known issues
- See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for code organization
- Read documentation in `docs/` directory

## Citation

If you use this code, please cite:

```bibtex
@article{sp-docreader,
  title={SP-DocReader: Self-Play Fine-Tuning for Document Vision-Language Models},
  author={Your Name},
  year={2024}
}
```
