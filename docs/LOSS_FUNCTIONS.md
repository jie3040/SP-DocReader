# Loss Functions Explained

## Overview

SP-DocReader uses two complementary loss functions during training:
1. **RDM Loss** (Reward Difference Maximization)
2. **GFL Loss** (Global Feature Learning)

## RDM Loss (Reward Difference Maximization)

### Mathematical Definition

```
L_RDM = -E[(y_w, y_l) ~ (π_θ, π_ref)] [log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x) - log π_θ(y_l|x) + log π_ref(y_l|x)))]
```

Simplified for our case (using ground truth as y_w):
```
L_RDM = -log σ(β * (log π_θ(y|x) - log π_ref(y|x)))
```

Where:
- `π_θ(y|x)`: Probability of generating y given x under policy model θ
- `π_ref(y|x)`: Probability of generating y given x under reference model
- `β`: Temperature parameter (typically 0.1)
- `σ`: Sigmoid function
- `y`: Ground truth output
- `x`: Input

### Intuition

The RDM loss encourages the policy model to:
1. Assign higher probability to correct outputs than the reference model
2. Create a self-improvement loop through iterative training
3. Learn from the difference between current and previous model

### Implementation

```python
def compute_rdm_loss(policy_logprobs, reference_logprobs, beta=0.1):
    """
    Compute RDM loss.

    Args:
        policy_logprobs: Log probabilities from policy model [batch_size, seq_len]
        reference_logprobs: Log probabilities from reference model [batch_size, seq_len]
        beta: Temperature parameter

    Returns:
        rdm_loss: Scalar loss value
    """
    # Compute log probability difference
    logprob_diff = policy_logprobs - reference_logprobs

    # Apply sigmoid with temperature
    rewards = torch.sigmoid(beta * logprob_diff)

    # Negative log likelihood
    rdm_loss = -torch.log(rewards).mean()

    return rdm_loss
```

## GFL Loss (Global Feature Learning)

### Mathematical Definition

```
L_GFL = -E[y ~ ground_truth] [Σ_i log(max_j P_θ(y_i | x)_j)]
```

Where:
- `y_i`: i-th token in ground truth sequence
- `P_θ(y_i | x)_j`: Probability of token y_i at position j
- `max_j`: Maximum over all positions j

### Intuition

Unlike standard cross-entropy which uses probability at the exact position:
```
Standard CE: -log P_θ(y_i | x)_i  (probability at position i)
```

GFL uses the maximum probability across all positions:
```
GFL: -log max_j P_θ(y_i | x)_j  (max probability across all positions)
```

This encourages the model to:
1. Learn position-invariant token representations
2. Improve generalization across different contexts
3. Capture global semantic features rather than position-specific patterns

### Implementation

```python
def compute_gfl_loss(logits, labels, ignore_index=-100):
    """
    Compute GFL loss.

    Args:
        logits: Model output logits [batch_size, seq_len, vocab_size]
        labels: Ground truth labels [batch_size, seq_len]
        ignore_index: Index to ignore in loss computation

    Returns:
        gfl_loss: Scalar loss value
    """
    batch_size, seq_len, vocab_size = logits.shape

    # Apply softmax to get probabilities
    probs = F.softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]

    # Mask for valid tokens
    mask = (labels != ignore_index)

    # Initialize loss
    total_loss = 0.0
    total_tokens = 0

    # For each sample in batch
    for b in range(batch_size):
        for i in range(seq_len):
            if mask[b, i]:
                token_id = labels[b, i]

                # Get probabilities for this token across all positions
                token_probs = probs[b, :, token_id]  # [seq_len]

                # Find maximum probability
                max_prob = token_probs.max()

                # Compute cross-entropy with max probability
                loss = -torch.log(max_prob + 1e-10)  # Add epsilon for numerical stability

                total_loss += loss
                total_tokens += 1

    # Average over all tokens
    gfl_loss = total_loss / (total_tokens + 1e-10)

    return gfl_loss
```

### Optimized Implementation

```python
def compute_gfl_loss_optimized(logits, labels, ignore_index=-100):
    """
    Optimized GFL loss computation using gather operations.

    Args:
        logits: Model output logits [batch_size, seq_len, vocab_size]
        labels: Ground truth labels [batch_size, seq_len]
        ignore_index: Index to ignore in loss computation

    Returns:
        gfl_loss: Scalar loss value
    """
    # Apply softmax
    probs = F.softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]

    # Create mask for valid tokens
    mask = (labels != ignore_index).float()

    # Expand labels for gathering
    labels_expanded = labels.unsqueeze(1).expand(-1, probs.size(1), -1)  # [batch, seq_len, seq_len]

    # Gather probabilities for ground truth tokens at all positions
    # For each position i, get prob of label[i] at all positions j
    gathered_probs = torch.gather(probs, dim=2, index=labels_expanded)  # [batch, seq_len, seq_len]

    # Find maximum probability for each token across all positions
    max_probs, _ = gathered_probs.max(dim=1)  # [batch, seq_len]

    # Compute cross-entropy
    gfl_loss = -(torch.log(max_probs + 1e-10) * mask).sum() / (mask.sum() + 1e-10)

    return gfl_loss
```

## Combined Loss

### Formula

```
L_total = L_RDM + λ * L_GFL
```

Where `λ` (lambda) is a hyperparameter controlling the balance between the two losses.

### Implementation

```python
def compute_spdr_loss(policy_logits, policy_logprobs, reference_logprobs,
                      labels, gfl_lambda=0.3, beta=0.1):
    """
    Compute combined SP-DR loss.

    Args:
        policy_logits: Logits from policy model [batch_size, seq_len, vocab_size]
        policy_logprobs: Log probabilities from policy model [batch_size, seq_len]
        reference_logprobs: Log probabilities from reference model [batch_size, seq_len]
        labels: Ground truth labels [batch_size, seq_len]
        gfl_lambda: Weight for GFL loss
        beta: Temperature for RDM loss

    Returns:
        total_loss: Combined loss
        rdm_loss: RDM component
        gfl_loss: GFL component
    """
    # Compute RDM loss
    rdm_loss = compute_rdm_loss(policy_logprobs, reference_logprobs, beta)

    # Compute GFL loss
    gfl_loss = compute_gfl_loss_optimized(policy_logits, labels)

    # Combine losses
    total_loss = rdm_loss + gfl_lambda * gfl_loss

    return total_loss, rdm_loss, gfl_loss
```

## Comparison with Standard Methods

### Standard SFT
```python
# Standard cross-entropy at exact positions
loss = F.cross_entropy(logits.view(-1, vocab_size), labels.view(-1))
```

### SP-DR
```python
# RDM: Self-play improvement
rdm_loss = -log σ(β * (log π_θ - log π_ref))

# GFL: Global feature learning with max probability
gfl_loss = -log max_j P_θ(y_i)_j

# Combined
total_loss = rdm_loss + λ * gfl_loss
```

## Hyperparameter Selection

### GFL Lambda (λ)

| λ Value | Behavior | Use Case |
|---------|----------|----------|
| 0.0 | Pure RDM (self-play only) | When reference model is strong |
| 0.1-0.3 | Balanced (recommended) | General document understanding |
| 0.5-0.7 | More supervised | When ground truth is very reliable |
| 1.0 | Equal weight | Experimental |

### Beta (β)

| β Value | Behavior | Use Case |
|---------|----------|----------|
| 0.01 | Soft rewards | Early training stages |
| 0.1 | Standard (recommended) | General use |
| 1.0 | Sharp rewards | When model is well-trained |

## Loss Monitoring

During training, monitor:

1. **RDM Loss**: Should decrease, indicating policy model is improving over reference
2. **GFL Loss**: Should decrease, indicating better global feature learning
3. **Total Loss**: Combined metric for overall training progress
4. **Loss Ratio**: `GFL_Loss / RDM_Loss` - helps understand which component dominates

### Expected Behavior

```
Iteration 1:
  RDM Loss: High (policy similar to reference)
  GFL Loss: Medium
  Total Loss: High

Iteration 2-3:
  RDM Loss: Decreasing (policy improving)
  GFL Loss: Decreasing (better features)
  Total Loss: Decreasing

Iteration 4-5:
  RDM Loss: Low (policy much better than reference)
  GFL Loss: Low (good global features)
  Total Loss: Converged
```

## Debugging Tips

### RDM Loss Issues

**Problem**: RDM loss not decreasing
- Check if reference model is properly frozen
- Verify log probabilities are computed correctly
- Ensure beta value is appropriate

**Problem**: RDM loss becomes negative
- This is expected! Negative log of sigmoid can be negative
- Monitor the actual reward values (should be between 0 and 1)

### GFL Loss Issues

**Problem**: GFL loss much higher than RDM
- Increase λ to balance
- Check if max probability computation is correct
- Verify softmax is applied before max operation

**Problem**: GFL loss not decreasing
- Check if labels are correct
- Verify ignore_index is set properly
- Ensure numerical stability (add epsilon)

## References

- SPIN paper for RDM loss concept
- Custom GFL loss design for global feature learning
- Cross-entropy loss fundamentals
