# SP-DR Training Guide

## Overview

SP-DR (Self-Play Document Reader) is a training method that combines two complementary loss functions to improve document understanding models through self-play fine-tuning.

## Training Method

### Two Training Modes

#### 1. SFT (Supervised Fine-Tuning)
Standard supervised fine-tuning on document understanding tasks.

```bash
bash scripts/train/run_sft_training.sh
```

#### 2. SP-DR (Self-Play Document Reader)
Self-play fine-tuning with dual loss mechanism.

```bash
bash scripts/train/run_spdr_single_gpu.sh
```

## SP-DR Loss Components

### 1. RDM Loss (Reward Difference Maximization)

**Purpose**: Maximize the difference between policy model and reference model outputs.

**Formula**:
```
RDM_Loss = -log(σ(β * (log π_θ(y|x) - log π_ref(y|x))))
```

Where:
- `π_θ`: Policy model (current model being trained)
- `π_ref`: Reference model (frozen previous iteration model)
- `β`: Temperature parameter
- `σ`: Sigmoid function

**Intuition**: Encourages the policy model to generate responses that are better than the reference model, creating a self-improvement loop.

### 2. GFL Loss (Global Feature Learning)

**Purpose**: Learn global token representations by selecting maximum probabilities across all positions.

**Algorithm**:
```python
1. Get policy model logits: logits = model(input)
2. Apply softmax: probs = softmax(logits)  # Shape: [batch, seq_len, vocab_size]
3. For each ground truth token t at position i:
   a. Find max probability: max_prob = max(probs[:, :, t])
   b. Compute cross-entropy: loss_i = -log(max_prob)
4. GFL_Loss = mean(loss_i for all tokens)
```

**Key Difference from Standard SFT**:
- **Standard SFT**: Uses probability at the exact position `probs[i, t]`
- **GFL**: Uses maximum probability across all positions `max(probs[:, t])`

**Intuition**: Encourages the model to learn token representations that are position-invariant, improving generalization.

### Combined Loss

```
Total_Loss = RDM_Loss + λ * GFL_Loss
```

Where `λ` (lambda) is a configurable weight (default: 0.3).

## Training Configuration

### Key Parameters

```yaml
# Model
base_model: "Qwen/Qwen3-VL-4B"

# SP-DR Training
iterations: 5                # Number of self-play iterations
gfl_lambda: 0.3             # Weight for GFL loss

# Optimization
learning_rate: 1e-5
batch_size: 4
gradient_accumulation_steps: 4
max_grad_norm: 1.0

# Memory Optimization
gradient_checkpointing: true
mixed_precision: "bf16"
```

### Training Process

1. **Iteration 0**: Start with SFT-trained model
2. **Iteration 1-5**: SP-DR training
   - Load previous iteration model as reference
   - Train policy model with RDM + GFL loss
   - Save checkpoint for next iteration

## Single GPU vs Dual GPU

### Single GPU Setup
- Optimized for memory efficiency
- Gradient checkpointing enabled
- Smaller batch sizes with gradient accumulation

```bash
bash scripts/train/run_spdr_single_gpu.sh
```

### Dual GPU Setup
- Faster training with data parallelism
- Larger effective batch sizes
- Better GPU utilization

```bash
bash scripts/train/run_spdr_dual_gpu.sh
```

## Monitoring Training

### TensorBoard
```bash
tensorboard --logdir runs/
```

### Key Metrics to Monitor
- `train/rdm_loss`: RDM loss component
- `train/gfl_loss`: GFL loss component
- `train/total_loss`: Combined loss
- `train/learning_rate`: Current learning rate
- `eval/accuracy`: Evaluation accuracy

## Hyperparameter Tuning

### GFL Lambda (λ)
- **Lower values (0.1-0.3)**: More emphasis on RDM (self-play)
- **Higher values (0.5-0.7)**: More emphasis on GFL (supervised learning)
- **Recommended**: Start with 0.3 and adjust based on validation performance

### Learning Rate
- **SFT**: 1e-5 to 5e-5
- **SP-DR**: 5e-6 to 1e-5 (typically lower than SFT)

### Batch Size
- Depends on GPU memory
- Use gradient accumulation for effective larger batch sizes

## Troubleshooting

### Out of Memory (OOM)
1. Reduce batch size
2. Increase gradient accumulation steps
3. Enable gradient checkpointing
4. Use mixed precision training

### Loss Not Decreasing
1. Check learning rate (may be too high or too low)
2. Verify data loading is correct
3. Adjust GFL lambda weight
4. Check if reference model is properly frozen

### Unstable Training
1. Reduce learning rate
2. Increase gradient clipping threshold
3. Adjust GFL lambda to balance losses

## Best Practices

1. **Start with SFT**: Always train a good SFT model first before SP-DR
2. **Monitor Both Losses**: Track RDM and GFL separately to understand training dynamics
3. **Gradual Lambda Tuning**: Start with default 0.3, adjust incrementally
4. **Regular Evaluation**: Evaluate after each iteration to track improvement
5. **Save Checkpoints**: Keep checkpoints from each iteration for analysis

## Example Training Command

```bash
python scripts/train/train_spdr.py \
    --model_name_or_path Qwen/Qwen3-VL-4B \
    --data_path /path/to/data \
    --output_dir ./checkpoints/spdr_iter1 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-5 \
    --gfl_lambda 0.3 \
    --bf16 \
    --gradient_checkpointing \
    --logging_steps 10 \
    --save_steps 500
```

## References

- Original SPIN paper for RDM loss concept
- DocVLM architecture for document understanding
- Qwen3-VL-4B as base model
