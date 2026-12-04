"""04-06 Transformer: differential DAC output to single-ended 50 ohm output (DSP-014, Coilcraft SWB1010)."""

import numpy as np
from scipy import signal

from validation import check_number, check_optional_number, check_signal


# Pass the differential voltage of the I/V resistors through a 1:N transformer
def apply_transformer(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    turns_ratio: float,
    insertion_loss_db: float | None,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> dict:
    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Transformer input must be a voltage (unit "V").')

    # 1.2 Sampling rate and turns ratio
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Turns ratio", turns_ratio, "positive")

    # 1.3 Loss and corner frequencies
    check_optional_number("Insertion loss", insertion_loss_db, "non-negative")
    check_optional_number("Low corner frequency", low_corner_hz, "positive")
    check_optional_number("High corner frequency", high_corner_hz, "positive")
    if high_corner_hz is not None and high_corner_hz >= sampling_rate / 2:
        raise ValueError("High corner frequency must be below the Nyquist frequency.")
    if low_corner_hz is not None and high_corner_hz is not None and low_corner_hz >= high_corner_hz:
        raise ValueError("Low corner must be below the high corner.")

    # 2. Mid-band gain: turns ratio and insertion loss
    gain = turns_ratio * (1.0 if insertion_loss_db is None else 10 ** (-insertion_loss_db / 20))
    output = gain * np.asarray(samples, dtype=float)

    # 3. Low end: first-order high-pass of the magnetising inductance (bilinear, pre-warped)
    if low_corner_hz is not None:
        b, a = signal.butter(1, low_corner_hz, btype="highpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    # 4. High end: first-order low-pass of leakage inductance / winding capacitance
    if high_corner_hz is not None:
        b, a = signal.butter(1, high_corner_hz, btype="lowpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    return {"output": output, "gain": gain, "low_corner_hz": low_corner_hz, "high_corner_hz": high_corner_hz}


# Analog frequency response of the transformer model (same formulas as apply_transformer)
def transformer_response(
    frequencies: np.ndarray,
    turns_ratio: float,
    insertion_loss_db: float | None,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> np.ndarray:
    f = np.asarray(frequencies, dtype=float)
    h = np.full(f.shape, turns_ratio * (1.0 if insertion_loss_db is None else 10 ** (-insertion_loss_db / 20)),
                dtype=complex)
    if low_corner_hz is not None:
        h *= (1j * f / low_corner_hz) / (1 + 1j * f / low_corner_hz)
    if high_corner_hz is not None:
        h *= 1 / (1 + 1j * f / high_corner_hz)
    return h
