from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def quantize(x: Tensor, bits: Optional[int], max_val: Optional[float | Tensor] = None) -> Tensor:
    """Apply uniform symmetric quantization and return a dequantized tensor.

    This uses a straight-through estimator so the forward pass sees hardware-like
    quantized values while gradients still flow through the original tensor.

    Args:
        x: Input tensor to quantize.
        bits: Number of quantization bits. If `None` or >= 16, quantization is skipped.
        max_val: Optional clipping magnitude. When omitted, the tensor abs-max is used.

    Returns:
        Dequantized tensor that simulates quantized hardware behavior.
    """
    if bits is None or bits >= 16:
        return x
    if bits < 2:
        raise ValueError("bits must be at least 2 for symmetric quantization.")

    if max_val is None:
        clip_value = x.detach().abs().amax()
    else:
        clip_value = torch.as_tensor(max_val, device=x.device, dtype=x.dtype)
    clip_value = clip_value.clamp_min(torch.finfo(x.dtype).eps)

    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))
    scale = clip_value / max(qmax, 1)

    clipped = x.clamp(-clip_value, clip_value)
    quantized = torch.round(clipped / scale).clamp(qmin, qmax)
    dequantized = quantized * scale
    return x + (dequantized - x).detach()
