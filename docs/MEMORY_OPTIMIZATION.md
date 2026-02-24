# Memory Optimization Guide

## Overview

SP-DocReader training can be memory-intensive, especially when using SP-DR training with reference models. This guide provides strategies to optimize memory usage.

## Memory Challenges

### SP-DR Training
- **Two Models**: Policy model (trainable) + Reference model (frozen)
- **Generation Phase**: Requires additional memory for sequence generation
- **Batch Processing**: OCR features and embeddings for each sample

### Single GPU Constraints
- Limited VRAM (e.g., 48GB on A40)
- Need to fit both models + activations + gradients

## Optimization Strategies

### 1. Gradient Checkpointing

**What it does**: Trades computation for memory by recomputing activations during backward pass.

**Configuration**:
```yaml
memory:
  gradient_checkpointing: true
```

**Impact**: ~30-40% memory reduction, ~20% slower training

### 2. Mixed Precision Training

**What it does**: Uses FP16/BF16 for most operations, FP32 for critical operations.

**Configuration**:
```yaml
memory:
  mixed_precision: "bf16"  # or "fp16"
```

**Impact**: ~50% memory reduction, faster training on modern GPUs

**Recommendation**: Use BF16 on Ampere+ GPUs (A100, A40, etc.)

### 3. Batch Size and Gradient Accumulation

**Strategy**: Use small batch size with gradient accumulation to simulate larger batches.

**Configuration**:
```yaml
data:
  batch_size: 1
  accumulate_grad_batches: 32
```

**Effective batch size**: 1 × 32 = 32

**Impact**: Minimal memory increase, maintains training stability

### 4. Reduce Max Tokens

**What it does**: Limits the maximum sequence length during generation.

**Configuration**:
```yaml
generation:
  max_new_tokens: 768  # Reduce from 1024
```

**Impact**: Significant memory savings during generation phase

### 5. Empty CUDA Cache

**What it does**: Periodically clears unused GPU memory.

**Implementation**:
```python
if batch_idx % 10 == 0:
    torch.cuda.empty_cache()
```

**Impact**: Prevents memory fragmentation

### 6. Reduce Image Size

**What it does**: Limits input image resolution.

**Configuration**:
```yaml
data:
  max_image_size: 448  # Reduce from 512 or 768
```

**Impact**: Lower memory usage, slightly reduced image quality

### 7. Limit Validation Set

**What it does**: Uses subset of validation data.

**Configuration**:
```yaml
data:
  max_size_validation: 500
```

**Impact**: Faster validation, less memory during eval

### 8. Disable Data Loading Workers

**What it does**: Reduces CPU memory and avoids multiprocessing overhead.

**Configuration**:
```yaml
data:
  num_workers: 0
```

**Impact**: Slower data loading, but more stable on limited systems

## Memory Usage Breakdown

### SFT Training (Single GPU)
```
Model Parameters:        ~12 GB
Activations:            ~8 GB
Gradients:              ~12 GB
Optimizer States:       ~24 GB
-----------------------------------
Total:                  ~56 GB (with optimizations: ~28 GB)
```

### SP-DR Training (Single GPU)
```
Policy Model:           ~12 GB
Reference Model:        ~12 GB
Activations:            ~8 GB
Gradients:              ~12 GB
Optimizer States:       ~24 GB
Generation Buffer:      ~4 GB
-----------------------------------
Total:                  ~72 GB (with optimizations: ~36 GB)
```

## Recommended Configurations

### For 24GB GPU (RTX 3090, RTX 4090)
```yaml
data:
  batch_size: 1
  accumulate_grad_batches: 64
  max_image_size: 384
  num_workers: 0

generation:
  max_new_tokens: 512

memory:
  gradient_checkpointing: true
  mixed_precision: "bf16"
```

### For 48GB GPU (A40, A6000)
```yaml
data:
  batch_size: 1
  accumulate_grad_batches: 32
  max_image_size: 448
  num_workers: 0

generation:
  max_new_tokens: 768

memory:
  gradient_checkpointing: true
  mixed_precision: "bf16"
```

### For 80GB GPU (A100)
```yaml
data:
  batch_size: 2
  accumulate_grad_batches: 16
  max_image_size: 512
  num_workers: 2

generation:
  max_new_tokens: 1024

memory:
  gradient_checkpointing: true
  mixed_precision: "bf16"
```

## Monitoring Memory Usage

### During Training
```bash
# Watch GPU memory
watch -n 1 nvidia-smi

# Or use Python
python scripts/utils/monitor_memory.py
```

### TensorBoard Metrics
- `memory/allocated`: Current GPU memory allocated
- `memory/reserved`: Total GPU memory reserved
- `memory/max_allocated`: Peak memory usage

## Troubleshooting

### Out of Memory (OOM) Errors

**Symptom**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce batch_size to 1
2. Increase accumulate_grad_batches
3. Reduce max_new_tokens
4. Enable gradient_checkpointing
5. Reduce max_image_size
6. Set num_workers to 0

### Memory Leaks

**Symptom**: Memory usage increases over time

**Solutions**:
1. Call `torch.cuda.empty_cache()` periodically
2. Delete unused tensors explicitly
3. Use `with torch.no_grad():` for inference
4. Avoid keeping references to large tensors

### Slow Training

**Symptom**: Training is very slow despite low memory usage

**Solutions**:
1. Increase batch_size if memory allows
2. Reduce gradient_checkpointing frequency
3. Increase num_workers (if memory allows)
4. Use mixed precision training

## Best Practices

1. **Start Conservative**: Begin with smallest batch size and most aggressive optimizations
2. **Gradually Increase**: Incrementally increase batch size until you hit memory limits
3. **Monitor Continuously**: Watch memory usage throughout training
4. **Profile First**: Run a few batches to understand memory requirements
5. **Save Frequently**: Checkpoint often in case of OOM crashes

## Advanced Techniques

### CPU Offloading
Move reference model to CPU when not in use:
```python
ref_model.cpu()
# ... train policy model ...
ref_model.cuda()
```

### Activation Checkpointing
Checkpoint only specific layers:
```python
model.enable_gradient_checkpointing(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
```

### Flash Attention
Use memory-efficient attention:
```python
model.config.use_flash_attention = True
```

## References

- PyTorch Memory Management: https://pytorch.org/docs/stable/notes/cuda.html
- Mixed Precision Training: https://pytorch.org/docs/stable/amp.html
- Gradient Checkpointing: https://pytorch.org/docs/stable/checkpoint.html
