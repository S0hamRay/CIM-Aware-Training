from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import run_experiment, summarize_results
from cim_sim.utils.config import CIMConfig


def main() -> None:
    """Run CIM-aware training on MNIST with default hardware constraints."""
    config = CIMConfig(
        use_cim=True,
        quantize_gradients=True,
        dataset="mnist",
        device="auto",
        epochs=5,
        input_bits=8,
        weight_bits=8,
        adc_bits=8,
        grad_bits=8,
        noise_sigma=0.02,
        weight_noise_sigma=0.01,
    )
    results = run_experiment(config)
    summarize_results("cim", results)


if __name__ == "__main__":
    main()
