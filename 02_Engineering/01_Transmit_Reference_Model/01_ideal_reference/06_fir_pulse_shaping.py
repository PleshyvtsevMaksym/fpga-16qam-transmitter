"""01-06 FIR pulse shaping: full linear convolution with the RRC."""

import numpy as np

from validation import check_signal


# Filter samples with an FIR by full linear convolution
def apply_fir(samples: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    # 1. Input validation
    if samples is None or coefficients is None:
        raise ValueError("Samples and coefficients cannot be None.")

    samples = np.asarray(samples)
    coefficients = np.asarray(coefficients)
    check_signal(samples, "Samples", "numeric", require_finite=True)
    check_signal(coefficients, "Coefficients", "numeric", require_finite=True)

    # 2. FIR convolution
    convolution = np.convolve(samples, coefficients, mode="full")

    # 3. Output validation
    expected_length = samples.size + coefficients.size - 1

    if convolution.size != expected_length:
        raise RuntimeError("FIR output length mismatch.")

    if not np.all(np.isfinite(convolution)):
        raise ArithmeticError("FIR output contains NaN or Inf.")

    return convolution
