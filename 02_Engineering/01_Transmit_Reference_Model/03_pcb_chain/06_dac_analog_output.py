"""03-06 DAC output pins: AD9744 complementary currents IOUTA / IOUTB into the 24.9 ohm resistors R2 / R3."""

import numpy as np

from validation import check_number, check_signal


# Model signal -> pin currents and the differential voltage across R2 / R3 (what the transformer sees)
def convert_dac_output(
    samples: np.ndarray,
    full_scale: float,
    full_scale_current: float,
    resistor: float
) -> dict:

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=True)
    check_number("Full scale", full_scale, "positive")
    check_number("Full-scale current", full_scale_current, "positive")
    check_number("Resistor", resistor, "positive")

    # 2. Signal as a fraction of full scale, -1 ... +1
    x = samples / full_scale

    # 3. Complementary pin currents: IOUTA + IOUTB = I_FS
    current_a = full_scale_current * (1 + x) / 2
    current_b = full_scale_current * (1 - x) / 2

    # 4. Differential voltage: (IOUTA - IOUTB) * R
    voltage = (current_a - current_b) * resistor

    return {
        "signal": voltage,
        "full_scale": full_scale_current * resistor,
        "current_a": current_a,
        "current_b": current_b,
    }
