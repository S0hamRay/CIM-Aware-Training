from __future__ import annotations

import torch
from torch import Tensor


def apply_drift(W: Tensor, decay_factor: float = 1.0) -> Tensor:
    """Apply multiplicative conductance drift to weights.

    Args:
        W: Weight tensor.
        decay_factor: Multiplicative decay applied to the weights.

    Returns:
        Drifted weight tensor.
    """
    return W * decay_factor


def apply_stuck_faults(
    W: Tensor,
    fault_probability: float = 0.0,
    low_value: float | None = None,
    high_value: float | None = None,
) -> Tensor:
    """Randomly replace weights with stuck-at constants.

    Args:
        W: Weight tensor.
        fault_probability: Probability that any weight is faulty.
        low_value: Constant value used for stuck-at-low faults.
        high_value: Constant value used for stuck-at-high faults.

    Returns:
        Weight tensor with random stuck-at faults applied.
    """
    if fault_probability <= 0.0:
        return W

    clip_value = W.detach().abs().amax().clamp_min(torch.finfo(W.dtype).eps)
    low = torch.as_tensor(
        -clip_value if low_value is None else low_value,
        device=W.device,
        dtype=W.dtype,
    )
    high = torch.as_tensor(
        clip_value if high_value is None else high_value,
        device=W.device,
        dtype=W.dtype,
    )
    fault_mask = torch.rand_like(W) < fault_probability
    high_mask = torch.rand_like(W) < 0.5
    stuck_values = torch.where(high_mask, high, low)
    return torch.where(fault_mask, stuck_values, W)


def apply_asymmetric_update(
    W: Tensor,
    grad: Tensor,
    learning_rate: float = 1e-3,
    positive_scale: float = 1.0,
    negative_scale: float = 1.0,
) -> Tensor:
    """Apply updates with different magnitudes for positive and negative changes.

    Args:
        W: Current weight tensor.
        grad: Gradient tensor.
        learning_rate: Base learning rate.
        positive_scale: Scale factor for positive updates.
        negative_scale: Scale factor for negative updates.

    Returns:
        Updated weight tensor.
    """
    delta = -learning_rate * grad
    scale = torch.where(delta >= 0.0, positive_scale, negative_scale)
    return W + delta * scale
