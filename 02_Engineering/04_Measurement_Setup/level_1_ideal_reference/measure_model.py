"""Level 1: the ideal reference of the transmit model, measured with the virtual instruments."""

import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
import software                                          # adds the transmit model to the path
from model_measurement import measure, report

import params

compute_full_scale = import_module("03_physical_dac").compute_full_scale
run_ideal_reference_pipeline = import_module("05_pipeline").run_ideal_reference_pipeline


def main():
    ideal = run_ideal_reference_pipeline()
    full_scale = compute_full_scale(ideal["if_samples"], 0.0)
    measurement = measure(ideal["if_samples"], ideal, params.SAMPLE_RATE, full_scale)
    report(measurement, "Level 1: ideal reference", Path(__file__).parent / "results")


if __name__ == "__main__":
    main()
