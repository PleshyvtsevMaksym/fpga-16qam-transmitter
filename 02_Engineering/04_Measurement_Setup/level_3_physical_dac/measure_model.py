"""Level 3: the whole transmit model (ideal -> FPGA -> DAC -> analog output), measured on the load."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
import software                                          # adds the transmit model to the path
from model_measurement import measure, report

import main as transmit_model
import params


def main():
    ideal, fpga, dac, analog = transmit_model.run_transmitter()
    measurement = measure(analog["output"], ideal, dac["analog_sampling_rate"], analog["full_scale"],
                          params.LOAD_IMPEDANCE_OHM)
    report(measurement, "Level 3: transmit model on the load", Path(__file__).parent / "results")


if __name__ == "__main__":
    main()
