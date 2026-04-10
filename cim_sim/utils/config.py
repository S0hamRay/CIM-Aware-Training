from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CIMConfig:
    """Configuration shared by hardware, models, and training."""

    input_bits: int = 8
    weight_bits: int = 8
    adc_bits: int = 8
    grad_bits: int = 8
    noise_sigma: float = 0.02
    weight_noise_sigma: float = 0.01
    grad_noise_sigma: float = 0.0
    saturation_range: float = 6.0
    drift_factor: float = 1.0
    fault_probability: float = 0.0
    stuck_at_low: float = -1.0
    stuck_at_high: float = 1.0
    positive_update_scale: float = 1.0
    negative_update_scale: float = 1.0
    quantize_gradients: bool = True
    use_cim: bool = True
    use_bias: bool = True
    dataset: str = "mnist"
    data_dir: str = "data"
    batch_size: int = 128
    epochs: int = 5
    learning_rate: float = 1e-3
    hidden_dim: int = 256
    num_classes: int = 10
    num_workers: int = 2
    device: str = "cpu"
    seed: int = 42
    learning_rule: str = "backprop"
    local_learning_rate: float = 1e-3

    def copy(self, **overrides: object) -> "CIMConfig":
        """Return a shallow copy with selected overrides.

        Args:
            **overrides: Field values to replace.

        Returns:
            A new config instance.
        """
        values = self.__dict__.copy()
        values.update(overrides)
        return CIMConfig(**values)
