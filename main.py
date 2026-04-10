from __future__ import annotations

import argparse
import random

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cim_sim.models.cim_linear import replace_linear_layers
from cim_sim.training.train import evaluate, resolve_device, train
from cim_sim.utils.config import CIMConfig
from cim_sim.utils.metrics import estimate_model_energy, evaluate_noise_robustness


def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(config: CIMConfig) -> tuple[DataLoader, DataLoader, int]:
    """Create train and test dataloaders for MNIST or CIFAR-10.

    Args:
        config: Shared experiment configuration.

    Returns:
        Train loader, test loader, and flattened input dimensionality.
    """
    dataset_name = config.dataset.lower()
    if dataset_name == "mnist":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        train_dataset = datasets.MNIST(
            root=config.data_dir,
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.MNIST(
            root=config.data_dir,
            train=False,
            download=True,
            transform=transform,
        )
        input_dim = 28 * 28
    elif dataset_name == "cifar10":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2470, 0.2435, 0.2616),
                ),
            ]
        )
        train_dataset = datasets.CIFAR10(
            root=config.data_dir,
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.CIFAR10(
            root=config.data_dir,
            train=False,
            download=True,
            transform=transform,
        )
        input_dim = 32 * 32 * 3
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, test_loader, input_dim


def build_mlp(input_dim: int, hidden_dim: int, num_classes: int) -> nn.Module:
    """Build a small MLP classifier.

    Args:
        input_dim: Flattened input size.
        hidden_dim: Hidden layer width.
        num_classes: Number of classes.

    Returns:
        Instantiated MLP.
    """
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    )


def build_model(input_dim: int, config: CIMConfig) -> nn.Module:
    """Create a baseline or CIM-aware model based on the config.

    Args:
        input_dim: Flattened input size.
        config: Shared experiment config.

    Returns:
        Model ready for training.
    """
    model = build_mlp(input_dim, config.hidden_dim, config.num_classes)
    if config.use_cim:
        replace_linear_layers(model, config)
    return model


def summarize_results(name: str, results: dict[str, object]) -> None:
    """Print a compact experiment summary.

    Args:
        name: Human-readable experiment name.
        results: Experiment outputs returned by `run_experiment`.
    """
    test_metrics = results["test_metrics"]
    print(
        f"{name}: "
        f"test_loss={test_metrics['loss']:.4f}, "
        f"test_accuracy={test_metrics['accuracy']:.4f}, "
        f"energy_proxy={results['energy_proxy']:.2f}"
    )
    print(f"{name} robustness: {results['robustness']}")


def run_experiment(config: CIMConfig) -> dict[str, object]:
    """Run a full train/eval cycle for one configuration.

    Args:
        config: Experiment configuration.

    Returns:
        Dictionary containing training history, test metrics, and proxies.
    """
    set_seed(config.seed)
    device = resolve_device(config)
    train_loader, test_loader, input_dim = build_dataloaders(config)
    model = build_model(input_dim, config).to(device)

    history = train(model, train_loader, config, device=device)
    test_metrics = evaluate(model, test_loader, config, device=device)

    sample_batch = next(iter(test_loader))[0][: config.batch_size].to(device)
    effective_bit_width = 32 if not config.use_cim else max(
        config.input_bits,
        config.weight_bits,
        config.adc_bits,
    )
    energy = estimate_model_energy(model, sample_batch, effective_bit_width)

    noise_levels = sorted({0.0, max(config.noise_sigma, 0.01), max(config.noise_sigma * 2, 0.05)})
    robustness = evaluate_noise_robustness(model, test_loader, config, noise_levels, device)

    return {
        "config": config,
        "history": history,
        "test_metrics": test_metrics,
        "energy_proxy": energy,
        "robustness": robustness,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for experiments."""
    parser = argparse.ArgumentParser(description="CIM-aware training simulator")
    parser.add_argument("--mode", choices=("compare", "baseline", "cim"), default="compare")
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--input-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--adc-bits", type=int, default=8)
    parser.add_argument("--grad-bits", type=int, default=8)
    parser.add_argument("--noise-sigma", type=float, default=0.02)
    parser.add_argument("--weight-noise-sigma", type=float, default=0.01)
    parser.add_argument("--grad-noise-sigma", type=float, default=0.0)
    parser.add_argument("--drift-factor", type=float, default=1.0)
    parser.add_argument("--fault-probability", type=float, default=0.0)
    parser.add_argument("--learning-rule", type=str, default="backprop")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace, use_cim: bool) -> CIMConfig:
    """Convert parsed arguments into a CIMConfig.

    Args:
        args: Parsed command-line arguments.
        use_cim: Whether to enable CIM-aware layers and updates.

    Returns:
        Experiment configuration.
    """
    return CIMConfig(
        input_bits=args.input_bits,
        weight_bits=args.weight_bits,
        adc_bits=args.adc_bits,
        grad_bits=args.grad_bits,
        noise_sigma=args.noise_sigma if use_cim else 0.0,
        weight_noise_sigma=args.weight_noise_sigma if use_cim else 0.0,
        grad_noise_sigma=args.grad_noise_sigma if use_cim else 0.0,
        drift_factor=args.drift_factor if use_cim else 1.0,
        fault_probability=args.fault_probability if use_cim else 0.0,
        quantize_gradients=use_cim,
        use_cim=use_cim,
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        learning_rule=args.learning_rule,
    )


def main() -> None:
    """Run baseline, CIM, or comparison experiments from the command line."""
    args = parse_args()

    if args.mode == "baseline":
        baseline_results = run_experiment(config_from_args(args, use_cim=False))
        summarize_results("baseline", baseline_results)
        return

    if args.mode == "cim":
        cim_results = run_experiment(config_from_args(args, use_cim=True))
        summarize_results("cim", cim_results)
        return

    baseline_results = run_experiment(config_from_args(args, use_cim=False))
    cim_results = run_experiment(config_from_args(args, use_cim=True))
    summarize_results("baseline", baseline_results)
    summarize_results("cim", cim_results)


if __name__ == "__main__":
    main()
