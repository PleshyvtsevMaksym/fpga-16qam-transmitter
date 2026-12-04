"""Level 2: ideal reference -> bit-true FPGA, measured with the virtual instruments."""

import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
import software                                          # adds the transmit model to the path
from model_measurement import measure, report

import params

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline


def main():
    ideal = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline()
    measurement = measure(fpga["if_samples"], ideal, params.SAMPLE_RATE, fpga["full_scale"])
    report(measurement, "Level 2: bit-true FPGA", Path(__file__).parent / "results")


if __name__ == "__main__":
    main()
