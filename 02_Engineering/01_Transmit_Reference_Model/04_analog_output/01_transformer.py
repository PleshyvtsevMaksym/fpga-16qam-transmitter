"""04-01 Transformer T1: differential DAC output to a single-ended 50 ohm output (Coilcraft SWB1010, 1:1)."""

import numpy as np
from scipy import signal

from validation import check_number, check_optional_number, check_signal


# Turns ratio plus the two band edges of the datasheet: high-pass (magnetising L) and low-pass (leakage L)
def apply_transformer(
    samples: np.ndarray,
    sampling_rate: float,
    turns_ratio: float,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> np.ndarray:

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=True)
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Turns ratio", turns_ratio, "positive")
    check_optional_number("Low corner frequency", low_corner_hz, "positive")
    check_optional_number("High corner frequency", high_corner_hz, "positive")
    if high_corner_hz is not None and high_corner_hz >= sampling_rate / 2:
        raise ValueError("High corner frequency must be below the Nyquist frequency.")

    # 2. Mid-band gain = turns ratio
    output = turns_ratio * samples

    # 3. Low end: first-order high-pass
    if low_corner_hz is not None:
        b, a = signal.butter(1, low_corner_hz, btype="highpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    # 4. High end: first-order low-pass
    if high_corner_hz is not None:
        b, a = signal.butter(1, high_corner_hz, btype="lowpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    return output


# Analog frequency response of the same transformer model
def transformer_response(
    frequencies: np.ndarray,
    turns_ratio: float,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> np.ndarray:
    f = np.asarray(frequencies, dtype=float)
    h = turns_ratio * np.ones(f.shape, dtype=complex)

    if low_corner_hz is not None:
        h = h * (1j * f / low_corner_hz) / (1 + 1j * f / low_corner_hz)

    if high_corner_hz is not None:
        h = h / (1 + 1j * f / high_corner_hz)

    return h
