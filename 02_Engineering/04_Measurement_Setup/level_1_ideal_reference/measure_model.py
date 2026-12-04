"""Level 1: the ideal reference of the transmit model, measured with the virtual instruments."""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
import software                                          # adds the transmit model to the path
from model_measurement import measure, report

import params

run_ideal_reference_pipeline = import_module("05_pipeline").run_ideal_reference_pipeline


def main():
    ideal = run_ideal_reference_pipeline()
    full_scale = float(np.max(np.abs(ideal["if_samples"])))    # peak = full scale, as in the FPGA (back-off 0 dB)
    measurement = measure(ideal["if_samples"], ideal, params.SAMPLE_RATE, full_scale)
    report(measurement, "Level 1: ideal reference", Path(__file__).parent / "results")


if __name__ == "__main__":
    main()
