"""2.8 Pulse shaping and FIR filtering: sampled Root Raised Cosine pulse as FIR coefficients."""

import numpy as np

from validation import check_signal


# Sample the RRC pulse into FIR coefficients h[k], eq. (2.27), (2.28)
# Source: [STD] EN 300 429 cl. 9 (RRC, roll-off 0.15) | [BOOK] Proakis Problem 9.5, 9.6
def design_rrc(rolloff: float, span: int, samples_per_symbol: int) -> np.ndarray:
    # 1. Input validation
    if not np.isfinite(rolloff) or not (0 < rolloff <= 1):
        raise ValueError("Rolloff must be in the range (0, 1].")

    if type(span) is not int or span <= 0:
        raise ValueError("Span must be a positive integer.")

    if type(samples_per_symbol) is not int or samples_per_symbol <= 0:
        raise ValueError("Samples per symbol must be a positive integer.")

    if (span * samples_per_symbol) % 2 != 0:
        raise ValueError("Span * samples per symbol must be even.")

    # 2. Number of taps N_taps = S L + 1, K = (N_taps - 1) / 2 taps on each side of the centre
    num_taps = span * samples_per_symbol + 1
    k_max = (num_taps - 1) // 2

    # 3. h_c[n] = g_RRC(n / Fs) for -K <= n <= K, eq. (2.28); t / T_sym = n / L
    raw = []
    for n in range(-k_max, k_max + 1):
        t = n / samples_per_symbol

        # Limit at t = 0: 1 - a + 4a / pi
        if np.isclose(t, 0.0, atol=1e-12, rtol=0):
            value = 1 + rolloff * (4 / np.pi - 1)

        # Limit at t = +/- T_sym / (4a)
        elif np.isclose(abs(t), 1 / (4 * rolloff), atol=1e-12, rtol=0):
            value = (rolloff / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * rolloff))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * rolloff))
            )

        # RRC pulse, eq. (2.27)
        else:
            numerator = (
                np.sin(np.pi * t * (1 - rolloff))
                + 4 * rolloff * t * np.cos(np.pi * t * (1 + rolloff))
            )
            denominator = np.pi * t * (1 - (4 * rolloff * t) ** 2)
            value = numerator / denominator

        raw.append(value)

    h_raw = np.array(raw, dtype=float)

    # 4. Normalize to unit energy; index 0 ... N_taps - 1 is the shift to non-negative indices
    coefficients = h_raw / np.sqrt(np.sum(h_raw ** 2))

    if not np.isclose(np.sum(coefficients ** 2), 1.0):
        raise ValueError("RRC coefficients are not normalized.")

    # Group delay (N_taps - 1) / 2 samples, eq. (2.31)
    return coefficients


# Filter the upsampled I and Q with the FIR: y[n] = sum_k h[k] x[n - k], eq. (2.29)
# Source: [BOOK] Lyons eq. (5-6), Fig. 5-4
def apply_fir(samples: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    # 1. Input validation
    if samples is None or coefficients is None:
        raise ValueError("Samples and coefficients cannot be None.")

    samples = np.asarray(samples)
    coefficients = np.asarray(coefficients)
    check_signal(samples, "Samples", "numeric", require_finite=True)
    check_signal(coefficients, "Coefficients", "numeric", require_finite=True)

    # 2. Discrete convolution; real h filters I and Q separately
    output = np.convolve(samples, coefficients, mode="full")

    # 3. Output check
    if output.size != samples.size + coefficients.size - 1:
        raise RuntimeError("FIR output length mismatch.")

    if not np.all(np.isfinite(output)):
        raise ArithmeticError("FIR output contains NaN or Inf.")

    return output
