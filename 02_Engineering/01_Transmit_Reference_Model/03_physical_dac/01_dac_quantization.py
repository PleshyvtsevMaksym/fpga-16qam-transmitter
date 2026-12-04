"""03-01 DAC quantization: ideal N-bit DAC with two's complement codes."""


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

    # 5. Saturate digital codes (two's complement range)
    min_code = -(2 ** (num_bits - 1))
    max_code = 2 ** (num_bits - 1) - 1
    digital_codes = np.clip(digital_codes, min_code, max_code)

    # 6. Convert codes back to analog levels
    quantized_samples = digital_codes * delta

    return quantized_samples


# Compute the DAC full scale from the signal peak and the back-off
def compute_full_scale(samples: np.ndarray, backoff_db: float) -> float:
    # 1. Input validation
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D NumPy array.")

    if not np.isfinite(backoff_db) or backoff_db < 0:
        raise ValueError("Back-off must be a non-negative finite number in dB.")

    # 2. Signal peak
    peak = np.max(np.abs(samples))

    if peak == 0:
        raise ValueError("Samples must not be all zero.")

    # 3. Full scale above the peak by the back-off
    return float(peak * 10 ** (backoff_db / 20))
