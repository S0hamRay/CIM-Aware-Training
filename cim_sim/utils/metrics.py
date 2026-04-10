from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cim_sim.models.cim_linear import CIMLinear
from cim_sim.utils.config import CIMConfig


def compute_accuracy(logits: Tensor, targets: Tensor) -> float:
    """Compute top-1 accuracy for a batch.

    Args:
        logits: Model logits.
        targets: Ground-truth labels.

    Returns:
        Accuracy in the range [0, 1].
    """
    predictions = logits.argmax(dim=1)
    return (predictions == targets).float().mean().item()


def energy_proxy(num_operations: int, bit_width: int) -> float:
    """Estimate energy as a simple operation-bitwidth product.

    Args:
        num_operations: Estimated operation count.
        bit_width: Precision used by the operation.

    Returns:
        Scalar energy proxy.
    """
    return float(num_operations * bit_width)


def estimate_model_energy(model: nn.Module, sample_batch: Tensor, bit_width: int) -> float:
    """Estimate model energy from linear-layer MAC counts.

    Args:
        model: Model to profile.
        sample_batch: Representative input batch.
        bit_width: Precision used in the energy proxy.

    Returns:
        Estimated energy proxy for one forward pass.
    """
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    total_operations = 0

    def hook(module: nn.Module, inputs: tuple[Tensor, ...], _: Tensor) -> None:
        nonlocal total_operations
        x = inputs[0].reshape(-1, inputs[0].shape[-1])
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            total_operations += x.shape[0] * module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, (nn.Linear, CIMLinear)):
            hooks.append(module.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(sample_batch)
    if was_training:
        model.train()

    for handle in hooks:
        handle.remove()

    return energy_proxy(total_operations, bit_width)


def evaluate_noise_robustness(
    model: nn.Module,
    dataloader: DataLoader,
    config: CIMConfig,
    noise_levels: Iterable[float],
    device: torch.device,
) -> dict[float, float]:
    """Evaluate accuracy across multiple analog noise levels.

    Args:
        model: Model to evaluate.
        dataloader: Evaluation dataloader.
        config: Shared hardware config whose noise level is temporarily overridden.
        noise_levels: Sequence of noise standard deviations.
        device: Device used for evaluation.

    Returns:
        Mapping from noise sigma to accuracy.
    """
    original_noise = config.noise_sigma
    results: dict[float, float] = {}
    was_training = model.training
    model.eval()

    with torch.no_grad():
        for sigma in noise_levels:
            config.noise_sigma = sigma
            total_correct = 0.0
            total_examples = 0
            for inputs, targets in dataloader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                batch_size = targets.size(0)
                total_correct += compute_accuracy(logits, targets) * batch_size
                total_examples += batch_size
            results[float(sigma)] = total_correct / max(total_examples, 1)

    config.noise_sigma = original_noise
    if was_training:
        model.train()
    return results
