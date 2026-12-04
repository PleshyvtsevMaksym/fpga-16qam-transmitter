"""01-07 Quadrature IF modulation: complex baseband onto a digital IF."""

import numpy as np

from validation import check_below_nyquist, check_number, check_signal


# Move complex baseband onto a real IF carrier
def modulate_to_if(
    samples: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float
) -> np.ndarray:
    # 1. Input validation
    check_signal(samples, "Samples", "complex", require_finite=True)

    check_number("Sampling rate", sampling_rate, "positive")

    check_below_nyquist("Intermediate frequency", intermediate_frequency, sampling_rate)

    # 2. Generate sample indices
    n = np.arange(len(samples))

    # 3. Calculate carrier phase
    delta = 2 * np.pi * (intermediate_frequency / sampling_rate) * n

    # 4. Quadrature modulation
    i_data = np.real(samples) * np.cos(delta)
    q_data = np.imag(samples) * np.sin(delta)

    # 5. Combine I/Q components
    if_samples = i_data - q_data

    return if_samples
