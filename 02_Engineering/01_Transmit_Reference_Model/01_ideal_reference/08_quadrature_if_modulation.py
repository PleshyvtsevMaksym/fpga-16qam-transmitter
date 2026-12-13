"""2.9 Quadrature modulation and IF generation: s[n] = I[n] cos(phi[n]) - Q[n] sin(phi[n]) with an NCO phase."""

import numpy as np

from validation import check_number, check_signal


# Move the complex baseband to a real IF signal with an NCO
# Source: [BOOK] Proakis eq. (2.1-8), (2.1-10), (2.1-12) | Lyons eq. (2-2)
def quadrature_if_modulation(
    baseband: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float,
    baseband_bandwidth: float
) -> np.ndarray:
    # 1. Input validation
    check_signal(baseband, "Baseband", "complex", require_finite=True)
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Intermediate frequency", intermediate_frequency, "positive")
    check_number("Baseband bandwidth", baseband_bandwidth, "non-negative")

    # 2. IF inside the first Nyquist zone: B_BB < f_IF < Fs / 2 - B_BB, eq. (2.33)
    if not (baseband_bandwidth < intermediate_frequency < sampling_rate / 2 - baseband_bandwidth):
        raise ValueError("Intermediate frequency must satisfy B_BB < f_IF < Fs / 2 - B_BB.")

    # 3. NCO phase increment per sample, eq. (2.34)
    phase_increment = 2 * np.pi * intermediate_frequency / sampling_rate

    # 4. s[n] = I[n] cos(phi[n]) - Q[n] sin(phi[n]), eq. (2.35);
    #    cos and sin come from the same phase, the phase wraps after a full turn
    if_samples = np.zeros(len(baseband))
    phase = 0.0
    for n in range(len(baseband)):
        i_n = baseband[n].real
        q_n = baseband[n].imag
        if_samples[n] = i_n * np.cos(phase) - q_n * np.sin(phase)
        phase = (phase + phase_increment) % (2 * np.pi)

    return if_samples
