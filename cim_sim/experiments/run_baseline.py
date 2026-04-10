from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import run_experiment, summarize_results
from cim_sim.utils.config import CIMConfig


def main() -> None:
    """Run a standard floating-point baseline experiment on MNIST."""
    config = CIMConfig(
        use_cim=False,
        quantize_gradients=False,
        noise_sigma=0.0,
        weight_noise_sigma=0.0,
        grad_noise_sigma=0.0,
        drift_factor=1.0,
        fault_probability=0.0,
        dataset="mnist",
        device="auto",
        epochs=5,
    )
    results = run_experiment(config)
    summarize_results("baseline", results)


if __name__ == "__main__":
    main()
