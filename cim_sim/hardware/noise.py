from __future__ import annotations

import torch
from torch import Tensor


def add_gaussian_noise(x: Tensor, sigma: float) -> Tensor:
    """Inject zero-mean Gaussian noise into a tensor.

    Args:
        x: Tensor to perturb.
        sigma: Standard deviation of the noise.

    Returns:
        Noisy tensor.
    """
    if sigma <= 0.0:
        return x
    return x + torch.randn_like(x) * sigma


def add_weight_noise(W: Tensor, sigma: float) -> Tensor:
    """Inject Gaussian noise into a weight tensor.

    Args:
        W: Weight tensor.
        sigma: Standard deviation of the noise.

    Returns:
        Noisy weight tensor.
    """
    return add_gaussian_noise(W, sigma)
