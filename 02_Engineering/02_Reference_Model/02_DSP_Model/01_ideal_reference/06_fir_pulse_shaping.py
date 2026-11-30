"""01-06 FIR pulse shaping: full linear convolution with the RRC."""

import numpy as np

from validation import check_signal


# Source: [DESIGN] full linear convolution | Req: SYS-006 | Book: Lyons (FIR filters)
def apply_fir(samples: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """
    Filter samples with an FIR by full linear convolution.

    Every output is a weighted sum of the last input samples:
        y[n] = sum_k h[k] * x[n - k]
    "full" keeps the start-up and ending transients:
        len(y) = len(x) + len(h) - 1

    Parameters
    ----------
    samples : np.ndarray
        Input real or complex signal samples.
    coefficients : np.ndarray
        FIR filter coefficients.

    Returns
    -------
    np.ndarray
        Validated filtered signal samples.
    """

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
