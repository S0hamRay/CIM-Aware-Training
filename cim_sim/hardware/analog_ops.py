from __future__ import annotations

from torch import Tensor

from cim_sim.hardware.noise import add_gaussian_noise, add_weight_noise
from cim_sim.hardware.quantization import quantize
from cim_sim.utils.config import CIMConfig


def analog_matmul(x: Tensor, W: Tensor, config: CIMConfig) -> Tensor:
    """Simulate CIM-style matrix multiplication with hardware constraints.

    Args:
        x: Activation tensor whose trailing dimension matches `W.shape[0]`.
        W: Weight matrix with shape [in_features, out_features].
        config: Shared CIM simulation configuration.

    Returns:
        Output tensor after quantization, noise, saturation, and ADC simulation.
    """
    x_q = quantize(x, config.input_bits)
    W_q = quantize(W, config.weight_bits)
    W_eff = add_weight_noise(W_q, config.weight_noise_sigma)

    y = x_q @ W_eff
    y = add_gaussian_noise(y, config.noise_sigma)
    y = y.clamp(-config.saturation_range, config.saturation_range)
    y = quantize(y, config.adc_bits, max_val=config.saturation_range)
    return y
