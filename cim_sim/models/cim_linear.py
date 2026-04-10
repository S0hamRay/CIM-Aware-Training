from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cim_sim.hardware.analog_ops import analog_matmul
from cim_sim.hardware.nonidealities import apply_drift, apply_stuck_faults
from cim_sim.utils.config import CIMConfig


class CIMLinear(nn.Module):
    """Linear layer whose forward pass simulates CIM hardware constraints."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[CIMConfig] = None,
    ) -> None:
        """Initialize a CIM-aware linear layer.

        Args:
            in_features: Number of input features.
            out_features: Number of output features.
            bias: Whether to include a learnable bias.
            config: Shared CIM simulation config.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or CIMConfig()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.cached_input: Optional[Tensor] = None
        self.cached_output: Optional[Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the layer weights like a standard linear layer."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply CIM-aware matrix multiplication and optional bias.

        Args:
            x: Input tensor with trailing dimension `in_features`.

        Returns:
            Output tensor with trailing dimension `out_features`.
        """
        effective_weight = self.weight
        if self.config.drift_factor != 1.0:
            effective_weight = apply_drift(effective_weight, self.config.drift_factor)
        if self.config.fault_probability > 0.0:
            effective_weight = apply_stuck_faults(
                effective_weight,
                fault_probability=self.config.fault_probability,
                low_value=self.config.stuck_at_low,
                high_value=self.config.stuck_at_high,
            )

        output = analog_matmul(x, effective_weight.t(), self.config)
        if self.bias is not None:
            output = output + self.bias

        self.cached_input = x.detach().reshape(-1, self.in_features)
        self.cached_output = output.detach().reshape(-1, self.out_features)
        return output

    def extra_repr(self) -> str:
        """Return a concise layer representation."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )

    @classmethod
    def from_linear(cls, linear: nn.Linear, config: CIMConfig) -> "CIMLinear":
        """Create a CIMLinear layer from an existing nn.Linear module.

        Args:
            linear: Source floating-point linear layer.
            config: Shared CIM simulation config.

        Returns:
            New CIMLinear module with copied parameters.
        """
        cim_layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            config=config,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)
        cim_layer.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and cim_layer.bias is not None:
            cim_layer.bias.data.copy_(linear.bias.data)
        return cim_layer


def replace_linear_layers(module: nn.Module, config: CIMConfig) -> nn.Module:
    """Recursively replace all nn.Linear modules with CIMLinear modules.

    Args:
        module: Root module to transform.
        config: Shared CIM simulation config.

    Returns:
        The transformed module.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, CIMLinear.from_linear(child, config))
        else:
            replace_linear_layers(child, config)
    return module
