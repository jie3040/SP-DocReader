"""
SP-DR (Self-Play Document Reader) Loss Functions

This module implements the two loss components for SP-DR training:
1. RDM Loss (Reward Difference Maximization) - formerly SPIN loss
2. GFL Loss (Global Feature Learning) - variant SFT with max probability selection
"""

import torch
import torch.nn.functional as F
from typing import Tuple
from loguru import logger


def compute_rdm_loss(
    policy_real_logps: torch.FloatTensor,
    policy_generated_logps: torch.FloatTensor,
    opponent_real_logps: torch.FloatTensor,
    opponent_generated_logps: torch.FloatTensor,
    beta: float = 0.1,
    loss_type: str = "sigmoid",
) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Compute RDM (Reward Difference Maximization) Loss

    This is the self-play loss that maximizes the difference between
    policy model and reference model outputs.

    Args:
        policy_real_logps: Log probabilities from policy model on real data
        policy_generated_logps: Log probabilities from policy model on generated data
        opponent_real_logps: Log probabilities from reference model on real data
        opponent_generated_logps: Log probabilities from reference model on generated data
        beta: Temperature parameter for scaling rewards
        loss_type: Type of loss function ("sigmoid" or "relu")

    Returns:
        losses: RDM loss values
        real_rewards: Rewards for real data
        generated_rewards: Rewards for generated data
    """
    # Compute rewards
    real_rewards = policy_real_logps - policy_generated_logps.detach()
    generated_rewards = opponent_real_logps - opponent_generated_logps

    # Compute loss based on type
    if loss_type == "sigmoid":
        losses = -F.logsigmoid(beta * real_rewards)
        losses -= F.logsigmoid(-beta * generated_rewards)
    elif loss_type == "relu":
        losses = F.relu(1 - beta * real_rewards)
        losses += F.relu(1 + beta * generated_rewards)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    return losses, real_rewards, generated_rewards


def compute_gfl_loss(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
    ignore_index: int = -100,
) -> torch.FloatTensor:
    """
    Compute GFL (Global Feature Learning) Loss

    This is a variant of supervised fine-tuning where for each ground truth token,
    we select the maximum probability across all output positions instead of just
    the probability at the exact position.

    Args:
        logits: Model output logits [batch_size, seq_len, vocab_size]
        labels: Ground truth labels [batch_size, seq_len]
        ignore_index: Index to ignore in loss computation (default: -100)

    Returns:
        gfl_loss: Scalar loss value
    """
    batch_size, seq_len, vocab_size = logits.shape

    # Apply softmax to get probabilities
    probs = F.softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]

    # Create mask for valid tokens
    mask = (labels != ignore_index).float()  # [batch_size, seq_len]

    # Initialize loss accumulator
    total_loss = 0.0
    total_tokens = 0

    # Process each sample in batch
    for b in range(batch_size):
        # Get valid positions for this sample
        valid_positions = mask[b].nonzero(as_tuple=True)[0]

        if len(valid_positions) == 0:
            continue

        # Get labels for valid positions
        valid_labels = labels[b, valid_positions]  # [num_valid]

        # Get probabilities for this sample
        sample_probs = probs[b]  # [seq_len, vocab_size]

        # For each valid token, find max probability across all positions
        for i, token_id in enumerate(valid_labels):
            # Get probabilities for this token across all positions
            token_probs = sample_probs[:, token_id]  # [seq_len]

            # Find maximum probability
            max_prob = token_probs.max()

            # Compute cross-entropy with max probability
            loss = -torch.log(max_prob + 1e-10)  # Add epsilon for numerical stability

            total_loss += loss
            total_tokens += 1

    # Average over all tokens
    if total_tokens > 0:
        gfl_loss = total_loss / total_tokens
    else:
        gfl_loss = torch.tensor(0.0, device=logits.device)

    return gfl_loss


def compute_gfl_loss_optimized(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
    ignore_index: int = -100,
) -> torch.FloatTensor:
    """
    Optimized version of GFL loss using vectorized operations

    Args:
        logits: Model output logits [batch_size, seq_len, vocab_size]
        labels: Ground truth labels [batch_size, seq_len]
        ignore_index: Index to ignore in loss computation

    Returns:
        gfl_loss: Scalar loss value
    """
    batch_size, seq_len, vocab_size = logits.shape

    # Apply softmax
    probs = F.softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]

    # Create mask for valid tokens
    mask = (labels != ignore_index).float()  # [batch_size, seq_len]

    # Clamp labels to valid range for gathering
    labels_clamped = labels.clamp(min=0)  # [batch_size, seq_len]

    # Expand labels for gathering across all positions
    # We want to gather probs[b, :, labels[b, i]] for all b, i
    labels_expanded = labels_clamped.unsqueeze(1).expand(-1, seq_len, -1)  # [batch, seq_len, seq_len]

    # Gather probabilities: for each position i, get prob of label[i] at all positions j
    gathered_probs = torch.gather(probs, dim=2, index=labels_expanded)  # [batch, seq_len, seq_len]

    # Find maximum probability for each token across all positions
    max_probs, _ = gathered_probs.max(dim=1)  # [batch, seq_len]

    # Compute cross-entropy
    gfl_loss = -(torch.log(max_probs + 1e-10) * mask).sum() / (mask.sum() + 1e-10)

    return gfl_loss


def compute_spdr_loss(
    policy_logits: torch.FloatTensor,
    policy_real_logps: torch.FloatTensor,
    policy_generated_logps: torch.FloatTensor,
    opponent_real_logps: torch.FloatTensor,
    opponent_generated_logps: torch.FloatTensor,
    labels: torch.LongTensor,
    gfl_lambda: float = 0.3,
    beta: float = 0.1,
    loss_type: str = "sigmoid",
    ignore_index: int = -100,
    use_optimized_gfl: bool = True,
) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Compute combined SP-DR loss: RDM + GFL

    Args:
        policy_logits: Logits from policy model [batch_size, seq_len, vocab_size]
        policy_real_logps: Log probabilities from policy model on real data
        policy_generated_logps: Log probabilities from policy model on generated data
        opponent_real_logps: Log probabilities from reference model on real data
        opponent_generated_logps: Log probabilities from reference model on generated data
        labels: Ground truth labels [batch_size, seq_len]
        gfl_lambda: Weight for GFL loss (default: 0.3)
        beta: Temperature for RDM loss
        loss_type: Type of RDM loss
        ignore_index: Index to ignore in GFL loss
        use_optimized_gfl: Whether to use optimized GFL implementation

    Returns:
        total_loss: Combined loss
        rdm_loss: RDM loss component
        gfl_loss: GFL loss component
    """
    # Compute RDM loss
    rdm_losses, real_rewards, generated_rewards = compute_rdm_loss(
        policy_real_logps,
        policy_generated_logps,
        opponent_real_logps,
        opponent_generated_logps,
        beta=beta,
        loss_type=loss_type,
    )
    rdm_loss = rdm_losses.mean()

    # Compute GFL loss
    if use_optimized_gfl:
        gfl_loss = compute_gfl_loss_optimized(policy_logits, labels, ignore_index)
    else:
        gfl_loss = compute_gfl_loss(policy_logits, labels, ignore_index)

    # Combined loss
    total_loss = rdm_loss + gfl_lambda * gfl_loss

    return total_loss, rdm_loss, gfl_loss
