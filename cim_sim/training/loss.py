from __future__ import annotations

from torch import nn


def build_loss(name: str = "cross_entropy") -> nn.Module:
    """Create a training loss by name.

    Args:
        name: Loss identifier.

    Returns:
        Instantiated loss module.
    """
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unsupported loss: {name}")
