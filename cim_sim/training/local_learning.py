from __future__ import annotations

from typing import Optional

from torch import Tensor

from cim_sim.models.cim_linear import CIMLinear


def hebbian_rule(pre: Tensor, post: Tensor, eta: float) -> Tensor:
    """Compute a Hebbian weight update.

    Args:
        pre: Presynaptic activities with shape [batch, in_features].
        post: Postsynaptic activities with shape [batch, out_features].
        eta: Local learning rate.

    Returns:
        Weight update tensor with shape [out_features, in_features].
    """
    batch_size = max(pre.shape[0], 1)
    return eta * (post.transpose(0, 1) @ pre) / batch_size


def three_factor_rule(pre: Tensor, post: Tensor, error: Tensor, eta: float) -> Tensor:
    """Compute a three-factor local learning update.

    Args:
        pre: Presynaptic activities with shape [batch, in_features].
        post: Postsynaptic activities with shape [batch, out_features].
        error: Error modulation with shape [batch, out_features] or [1, out_features].
        eta: Local learning rate.

    Returns:
        Weight update tensor with shape [out_features, in_features].
    """
    if error.ndim == 1:
        error = error.unsqueeze(0)
    if error.shape[0] == 1:
        error = error.expand(post.shape[0], -1)

    modulated_post = post * error
    batch_size = max(pre.shape[0], 1)
    return eta * (modulated_post.transpose(0, 1) @ pre) / batch_size


def apply_local_learning(
    layer: CIMLinear,
    rule: str,
    eta: float,
    error: Optional[Tensor] = None,
) -> None:
    """Update a CIMLinear layer with a local learning rule.

    Args:
        layer: Layer containing cached presynaptic and postsynaptic activity.
        rule: Learning rule name: `hebbian` or `three_factor`.
        eta: Local learning rate.
        error: Optional modulatory error term for the three-factor rule.
    """
    if layer.cached_input is None or layer.cached_output is None:
        raise ValueError("CIMLinear must run a forward pass before local updates.")

    if rule == "hebbian":
        delta = hebbian_rule(layer.cached_input, layer.cached_output, eta)
        bias_delta = eta * layer.cached_output.mean(dim=0)
    elif rule == "three_factor":
        if error is None:
            raise ValueError("three_factor learning requires an error signal.")
        delta = three_factor_rule(layer.cached_input, layer.cached_output, error, eta)
        if error.ndim == 1:
            error = error.unsqueeze(0)
        if error.shape[0] == 1:
            error = error.expand(layer.cached_output.shape[0], -1)
        bias_delta = eta * (layer.cached_output * error).mean(dim=0)
    else:
        raise ValueError(f"Unsupported local learning rule: {rule}")

    layer.weight.data.add_(delta.to(device=layer.weight.device, dtype=layer.weight.dtype))
    if layer.bias is not None:
        layer.bias.data.add_(bias_delta.to(device=layer.bias.device, dtype=layer.bias.dtype))
