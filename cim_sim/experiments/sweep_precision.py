from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import run_experiment
from cim_sim.utils.config import CIMConfig


def main() -> None:
    """Sweep CIM precision and report accuracy, energy proxy, and robustness."""
    bit_widths = (2, 4, 8)
    summaries: list[dict[str, object]] = []

    for bits in bit_widths:
        config = CIMConfig(
            use_cim=True,
            quantize_gradients=True,
            dataset="mnist",
            device="auto",
            epochs=5,
            input_bits=bits,
            weight_bits=bits,
            adc_bits=bits,
            grad_bits=bits,
            noise_sigma=0.02,
            weight_noise_sigma=0.01,
        )
        results = run_experiment(config)
        summaries.append(
            {
                "bits": bits,
                "accuracy": results["test_metrics"]["accuracy"],
                "energy_proxy": results["energy_proxy"],
                "robustness": results["robustness"],
            }
        )

    for summary in summaries:
        print(
            f"bits={summary['bits']} "
            f"accuracy={summary['accuracy']:.4f} "
            f"energy_proxy={summary['energy_proxy']:.2f} "
            f"robustness={summary['robustness']}"
        )


if __name__ == "__main__":
    main()
