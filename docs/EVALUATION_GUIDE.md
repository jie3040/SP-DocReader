# Evaluation Guide

## Overview

This guide explains how to evaluate SP-DocReader models on document understanding tasks.

## Evaluation Metrics

### Primary Metrics

1. **CER (Character Error Rate)**
   - Measures character-level accuracy for OCR tasks
   - Lower is better
   - Formula: `CER = (S + D + I) / N`
     - S: Substitutions
     - D: Deletions
     - I: Insertions
     - N: Total characters in reference

2. **NED (Normalized Edit Distance)**
   - Normalized version of edit distance
   - Range: [0, 1], where 1 is perfect match
   - Formula: `NED = 1 - (edit_distance / max(len(pred), len(ref)))`

3. **Accuracy**
   - Exact match accuracy
   - Percentage of predictions that exactly match ground truth

### Secondary Metrics

4. **BLEU Score**
   - Measures n-gram overlap
   - Common in machine translation

5. **F1 Score**
   - Harmonic mean of precision and recall
   - Useful for token-level evaluation

## Running Evaluation

### Basic Evaluation

```bash
# Evaluate on validation set
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --data_path /path/to/vary_data \
    --split val \
    --output_dir ./eval_results
```

### Evaluation on Specific Dataset

```bash
# English only
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --data_path /path/to/vary_data \
    --split val \
    --use_en \
    --output_dir ./eval_results_en

# Chinese only
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --data_path /path/to/vary_data \
    --split val \
    --use_cn \
    --output_dir ./eval_results_cn
```

### Batch Evaluation

Evaluate multiple checkpoints:

```bash
bash scripts/eval/batch_evaluate.sh
```

## Evaluation Configuration

### Config File

Create `configs/eval_config.yaml`:

```yaml
# Evaluation Configuration
model:
  checkpoint_path: "/path/to/checkpoint.ckpt"
  base_model: "Qwen/Qwen3-VL-4B"

data:
  data_root: "/path/to/vary_data"
  split: "val"
  use_cn: true
  use_en: true
  max_samples: null  # null for all samples
  batch_size: 4

generation:
  max_new_tokens: 1024
  temperature: 1.0
  top_p: 0.9
  do_sample: false  # Use greedy decoding for evaluation

output:
  output_dir: "./eval_results"
  save_predictions: true
  save_metrics: true
```

### Run with Config

```bash
python scripts/eval/evaluate.py --config configs/eval_config.yaml
```

## Interpreting Results

### Output Files

After evaluation, you'll find:

1. **metrics.json**: Overall metrics
   ```json
   {
     "cer": 0.089,
     "ned": 0.911,
     "accuracy": 0.756,
     "num_samples": 2000
   }
   ```

2. **predictions.json**: Individual predictions
   ```json
   [
     {
       "image": "5226925/154.jpg",
       "ground_truth": "...",
       "prediction": "...",
       "cer": 0.05,
       "ned": 0.95
     }
   ]
   ```

3. **detailed_report.txt**: Human-readable report

### Understanding CER

- **CER < 0.05**: Excellent performance
- **CER 0.05-0.10**: Good performance
- **CER 0.10-0.20**: Acceptable performance
- **CER > 0.20**: Poor performance, needs improvement

### Understanding NED

- **NED > 0.95**: Excellent
- **NED 0.90-0.95**: Good
- **NED 0.80-0.90**: Acceptable
- **NED < 0.80**: Poor

## Comparing Models

### Compare SFT vs SP-DR

```bash
# Evaluate SFT model
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/sft_checkpoint.ckpt \
    --output_dir ./eval_sft

# Evaluate SP-DR model
python scripts/eval/evaluate.py \
    --checkpoint_path /path/to/spdr_checkpoint.ckpt \
    --output_dir ./eval_spdr

# Compare results
python scripts/eval/compare_results.py \
    --result1 ./eval_sft/metrics.json \
    --result2 ./eval_spdr/metrics.json
```

### Iteration Comparison

For SP-DR training, compare across iterations:

```bash
python scripts/eval/compare_iterations.py \
    --checkpoints \
        /path/to/iter1.ckpt \
        /path/to/iter2.ckpt \
        /path/to/iter3.ckpt \
        /path/to/iter4.ckpt \
        /path/to/iter5.ckpt \
    --output_dir ./iteration_comparison
```

## Visualization

### Plot Training Curves

```bash
python scripts/eval/plot_metrics.py \
    --tensorboard_dir runs/ \
    --output_dir ./plots
```

### Generate Comparison Charts

```bash
python scripts/eval/plot_comparison.py \
    --metrics_files \
        ./eval_iter1/metrics.json \
        ./eval_iter2/metrics.json \
        ./eval_iter3/metrics.json \
    --output comparison_chart.png
```

## Error Analysis

### Analyze Common Errors

```bash
python scripts/eval/analyze_errors.py \
    --predictions ./eval_results/predictions.json \
    --output_dir ./error_analysis
```

This will generate:
- Error distribution by type
- Most common error patterns
- Examples of worst predictions

### Visualize Predictions

```bash
python scripts/eval/visualize_predictions.py \
    --predictions ./eval_results/predictions.json \
    --data_root /path/to/vary_data \
    --num_samples 10 \
    --output_dir ./visualizations
```

## Best Practices

1. **Use Consistent Settings**: Always use same generation parameters for fair comparison
2. **Evaluate on Full Dataset**: Don't use subsets for final evaluation
3. **Multiple Runs**: Run evaluation multiple times with different seeds
4. **Save Everything**: Keep predictions for detailed analysis
5. **Document Changes**: Note any changes in evaluation setup

## Troubleshooting

### Slow Evaluation

**Solutions**:
- Increase batch_size
- Use GPU for inference
- Reduce max_new_tokens
- Use greedy decoding instead of sampling

### Out of Memory

**Solutions**:
- Reduce batch_size
- Reduce max_new_tokens
- Enable gradient_checkpointing (even for eval)
- Process in smaller chunks

### Inconsistent Results

**Solutions**:
- Set seed for reproducibility
- Use greedy decoding (do_sample=false)
- Check for data preprocessing differences
- Verify model checkpoint integrity

## Advanced Evaluation

### Cross-Dataset Evaluation

Evaluate on different datasets:

```bash
# Train on Vary, evaluate on DocBank
python scripts/eval/cross_dataset_eval.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --source_dataset vary \
    --target_dataset docbank
```

### Few-Shot Evaluation

Test model's few-shot capabilities:

```bash
python scripts/eval/few_shot_eval.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --num_shots 5 \
    --num_trials 100
```

### Robustness Testing

Test model robustness to perturbations:

```bash
python scripts/eval/robustness_test.py \
    --checkpoint_path /path/to/checkpoint.ckpt \
    --perturbations noise,blur,rotation \
    --output_dir ./robustness_results
```

## Reporting Results

### Standard Format

When reporting results, include:

1. **Model Configuration**
   - Base model
   - Training method (SFT/SP-DR)
   - Number of iterations (for SP-DR)

2. **Training Details**
   - Dataset size
   - Training epochs
   - Hyperparameters

3. **Evaluation Setup**
   - Dataset split
   - Number of samples
   - Generation parameters

4. **Results**
   - Primary metrics (CER, NED)
   - Standard deviation (if multiple runs)
   - Comparison with baselines

### Example Report

```
Model: SP-DocReader (Qwen3-VL-4B)
Training: SP-DR (5 iterations)
Dataset: Vary (English + Chinese)

Results on Validation Set (2000 samples):
- CER: 8.97% (±0.15%)
- NED: 91.03% (±0.15%)
- Accuracy: 75.6%

Comparison with SFT Baseline:
- CER: 10.02% → 8.97% (-10.5% relative)
- NED: 89.98% → 91.03% (+1.05% absolute)
```
