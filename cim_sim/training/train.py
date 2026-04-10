from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cim_sim.hardware.noise import add_gaussian_noise
from cim_sim.hardware.nonidealities import (
    apply_asymmetric_update,
    apply_drift,
    apply_stuck_faults,
)
from cim_sim.hardware.quantization import quantize
from cim_sim.models.cim_linear import CIMLinear
from cim_sim.training.local_learning import apply_local_learning
from cim_sim.utils.config import CIMConfig
from cim_sim.utils.metrics import compute_accuracy


def resolve_device(config: CIMConfig, device: Optional[torch.device] = None) -> torch.device:
    """Resolve the training device from arguments and configuration.

    Args:
        config: Shared training configuration.
        device: Optional explicit device override.

    Returns:
        Torch device used for execution.
    """
    if device is not None:
        return device
    if config.device != "auto":
        return torch.device(config.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def update_parameters(model: nn.Module, config: CIMConfig) -> None:
    """Apply a manual update step with quantized and noisy gradients.

    Args:
        model: Model whose parameters should be updated.
        config: Shared CIM simulation config.
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is None:
                continue

            grad = param.grad
            if config.quantize_gradients:
                grad = quantize(grad, config.grad_bits)
            if config.grad_noise_sigma > 0.0:
                grad = add_gaussian_noise(grad, config.grad_noise_sigma)

            if config.use_cim and (
                config.positive_update_scale != 1.0 or config.negative_update_scale != 1.0
            ):
                param.data.copy_(
                    apply_asymmetric_update(
                        param.data,
                        grad,
                        learning_rate=config.learning_rate,
                        positive_scale=config.positive_update_scale,
                        negative_scale=config.negative_update_scale,
                    )
                )
            else:
                param.data.add_(-config.learning_rate * grad)

            if config.use_cim and param.ndim > 1:
                if config.drift_factor != 1.0:
                    param.data.copy_(apply_drift(param.data, config.drift_factor))
                if config.fault_probability > 0.0:
                    param.data.copy_(
                        apply_stuck_faults(
                            param.data,
                            fault_probability=config.fault_probability,
                            low_value=config.stuck_at_low,
                            high_value=config.stuck_at_high,
                        )
                    )


def train(
    model: nn.Module,
    dataloader: DataLoader,
    config: CIMConfig,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> list[dict[str, float]]:
    """Train a model using either backpropagation or optional local rules.

    Args:
        model: Model to train.
        dataloader: Training data loader.
        config: Shared training and hardware config.
        criterion: Optional loss module.
        device: Optional execution device.

    Returns:
        Epoch-wise training metrics.
    """
    device = resolve_device(config, device)
    model.to(device)
    model.train()
    criterion = criterion or nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        epoch_loss = 0.0
        epoch_correct = 0.0
        epoch_examples = 0

        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            batch_size = targets.size(0)

            model.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)

            if config.learning_rule == "backprop":
                loss.backward()
                update_parameters(model, config)
            else:
                probabilities = torch.softmax(logits.detach(), dim=-1)
                targets_one_hot = torch.nn.functional.one_hot(
                    targets, num_classes=logits.shape[-1]
                ).to(probabilities.dtype)
                error_signal = (targets_one_hot - probabilities).mean(dim=1, keepdim=True)
                for module in model.modules():
                    if isinstance(module, CIMLinear):
                        apply_local_learning(
                            module,
                            rule=config.learning_rule,
                            eta=config.local_learning_rate,
                            error=error_signal,
                        )

            epoch_loss += loss.item() * batch_size
            epoch_correct += compute_accuracy(logits, targets) * batch_size
            epoch_examples += batch_size

        metrics = {
            "epoch": float(epoch + 1),
            "loss": epoch_loss / max(epoch_examples, 1),
            "accuracy": epoch_correct / max(epoch_examples, 1),
        }
        history.append(metrics)
        print(
            f"epoch={epoch + 1:03d} "
            f"loss={metrics['loss']:.4f} "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    return history


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    config: CIMConfig,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """Evaluate a model on a held-out dataset.

    Args:
        model: Model to evaluate.
        dataloader: Evaluation data loader.
        config: Shared training and hardware config.
        criterion: Optional loss module.
        device: Optional execution device.

    Returns:
        Dictionary containing loss and accuracy.
    """
    device = resolve_device(config, device)
    model.to(device)
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += compute_accuracy(logits, targets) * batch_size
            total_examples += batch_size

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }
