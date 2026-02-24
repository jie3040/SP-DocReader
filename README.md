# SP-DocReader

Self-Play Fine-Tuning for Document Vision-Language Models

## Overview

SP-DocReader is a novel training method for document understanding that combines self-play fine-tuning with global feature learning. Built on top of Qwen3-VL-4B, it integrates OCR capabilities and uses a dual-loss mechanism to improve document comprehension.

## Key Features

- **Dual Loss Mechanism**
  - **RDM Loss** (Reward Difference Maximization): Self-play loss that maximizes the difference between policy and reference models
  - **GFL Loss** (Global Feature Learning): Encourages position-invariant token representations

- **Architecture**
  - Base Model: Qwen3-VL-4B
  - OCR Module: Integrated EasyOCR for text extraction
  - Training: Supports both single and dual GPU configurations

- **Memory Optimization**
  - Gradient checkpointing
  - Mixed precision training (BF16)
  - Efficient batch processing

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd SP-DocReader

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

## Quick Start

### 1. Prepare Data

Place your Vary dataset in the following structure:

```
/path/to/vary_data/
├── train_en_18k.json
├── train_cn_18k.json
├── val_en_2k.json
├── val_cn_2k.json
└── data/
    └── pdf_data/
```

### 2. Training

#### SFT Training (First Step)

```bash
python scripts/train/train_sft.py \
    --config configs/sft_config.yaml
```

#### SP-DR Training (Second Step)

**Single GPU (48GB)**
```bash
bash scripts/train/run_spdr_single_gpu.sh
```

**Dual GPU (2x24GB or 2x48GB)**
```bash
bash scripts/train/run_spdr_dual_gpu.sh
```

### 3. Monitor Training

```bash
tensorboard --logdir runs/
```

## Configuration

Key parameters in `configs/spdr_config.yaml`:

```yaml
# SP-DR Loss Configuration
loss:
  gfl_lambda: 0.3          # Weight for GFL loss
  min_beta: 0.1            # Minimum beta for RDM loss
  max_beta: 0.5            # Maximum beta for RDM loss
  loss_type: "sigmoid"     # RDM loss type

# Training Configuration
training:
  iterations: 5            # Number of SP-DR iterations
  num_epochs: 1            # Epochs per iteration

# Data Configuration
data:
  batch_size: 1
  accumulate_grad_batches: 32
  max_image_size: 448
```

## Method

### SP-DR Loss

The SP-DR loss combines two components:

1. **RDM Loss**: Encourages the policy model to generate better responses than the reference model
   ```
   L_RDM = -log σ(β * (log π_θ(y_real|x) - log π_θ(y_gen|x)))
   ```

2. **GFL Loss**: For each ground truth token, selects the maximum probability across all output positions
   ```
   L_GFL = -Σ log(max_j P(y_i | x, j))
   ```

3. **Combined Loss**:
   ```
   L_total = L_RDM + λ * L_GFL
   ```
   where λ = 0.3 by default

### Training Process

1. **SFT Training** (4 epochs): Standard supervised fine-tuning
2. **SP-DR Training** (5 iterations):
   - Generate sequences using reference model
   - Compute RDM loss (self-play)
   - Compute GFL loss (global feature learning)
   - Train policy model with combined loss
   - Update reference model

## Project Structure

```
SP-DocReader/
├── docvlm/                    # Core implementation
│   ├── data/                  # Data loading
│   ├── model/                 # Model architectures
│   ├── train/                 # Training utilities
│   │   └── spdr_loss.py      # SP-DR loss functions
│   └── modalities/            # OCR module
├── scripts/                   # Training scripts
│   └── train/
│       ├── train_spdr_single_gpu.py
│       ├── train_spdr_dual_gpu.py
│       ├── run_spdr_single_gpu.sh
│       └── run_spdr_dual_gpu.sh
├── configs/                   # Configuration files
│   ├── spdr_config.yaml
│   └── sft_config.yaml
└── docs/                      # Documentation
```

## Documentation

- [Quick Start Guide](QUICKSTART.md) - Detailed setup and usage
- [Training Guide](docs/SPDR_TRAINING_GUIDE.md) - Comprehensive training instructions
- [Loss Functions](docs/LOSS_FUNCTIONS.md) - Mathematical details of loss functions
- [Memory Optimization](docs/MEMORY_OPTIMIZATION.md) - Tips for memory-efficient training
- [Evaluation Guide](docs/EVALUATION_GUIDE.md) - Model evaluation procedures

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+
- 48GB+ GPU memory (for SP-DR training)
- 24GB+ GPU memory (for SFT training)

See [requirements.txt](requirements.txt) for full dependencies.

## Performance

Expected improvements over baseline SFT:
- CER reduction: 1-2%
- Better position-invariant representations
- Improved document understanding

## Citation

If you use this code in your research, please cite:

```bibtex
@article{sp-docreader,
  title={SP-DocReader: Self-Play Fine-Tuning for Document Vision-Language Models},
  author={Your Name},
  year={2024}
}
```

## License

MIT License

## Acknowledgments

- Built on [Qwen-VL](https://github.com/QwenLM/Qwen-VL)
- Inspired by [SPIN](https://arxiv.org/abs/2401.01335)
- Uses [EasyOCR](https://github.com/JaidedAI/EasyOCR) for text extraction

## Contact

For questions and issues, please open an issue on GitHub.
