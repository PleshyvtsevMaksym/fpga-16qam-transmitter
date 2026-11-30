"""01-07 Quadrature IF modulation: complex baseband onto a digital IF."""

import numpy as np

from validation import check_below_nyquist, check_number, check_signal


# Source: [DESIGN] digital IF, quadrature modulation | Req: SYS-013 | Book: Proakis (bandpass signals)
def modulate_to_if(
    samples: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float
) -> np.ndarray:
    """
    Move complex baseband onto a real IF carrier.

    I rides on the cosine, Q on the sine:
        x[n] = I[n] * cos(2 pi fc n / Fs) - Q[n] * sin(2 pi fc n / Fs)
    n counts over the whole signal, so the carrier phase is continuous.

    Parameters
    ----------
    samples : np.ndarray
        Complex baseband samples I + jQ.
    sampling_rate : float
        Sampling frequency Fs in Hz.
    intermediate_frequency : float
        Carrier frequency fc in Hz, 0 < fc < Fs / 2.

    Returns
    -------
    np.ndarray
        Real-valued IF samples, same length as the input.
    """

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
