"""03-01 DAC quantization: ideal 14-bit DAC; levels are symmetric around zero (straight binary codes on the board)."""

import numpy as np

from validation import check_integer, check_number, check_signal


# Quantize samples to the 2^N output levels of an ideal N-bit DAC
def quantize_dac(
    samples: np.ndarray,
    num_bits: int | None,
    full_scale: float
) -> np.ndarray:
    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=True)

    if num_bits is not None:
        check_integer("DAC resolution", num_bits, 1)

        check_number("Full scale", full_scale, "positive")

    # 2. Ideal DAC bypass
    if num_bits is None:
        return samples.copy()

    # 3. Calculate LSB
    delta = 2 * full_scale / (2 ** num_bits)

    # 4. Convert samples to digital codes
    digital_codes = np.round(samples / delta)

    # 5. Saturate to the 2^N levels (code - 2^(N-1) of the straight binary code)
    min_code = -(2 ** (num_bits - 1))
    max_code = 2 ** (num_bits - 1) - 1
    digital_codes = np.clip(digital_codes, min_code, max_code)

    # 6. Convert codes back to analog levels
    quantized_samples = digital_codes * delta

    return quantized_samples
