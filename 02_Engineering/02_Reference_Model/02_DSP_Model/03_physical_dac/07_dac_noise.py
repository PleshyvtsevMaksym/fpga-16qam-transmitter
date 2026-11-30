"""03-07 DAC noise: white output noise of the DAC from its datasheet NSD."""

import numpy as np

from validation import check_number, check_signal


# Source: [DS] AD9744 Rev. C (NSD) | Req: DSP-006, DSP-015
def add_dac_noise(
    samples: np.ndarray,
    nsd_dbfs_hz: float | None,
    full_scale: float,
    sampling_rate: float,
    seed: int | None
) -> np.ndarray:
    """
    Add the white output noise of the DAC from its NSD in dBFS/Hz.

    The NSD is relative to a full-scale sine and spread over 0 ... Fs/2:
        P_noise = (full_scale^2 / 2) * 10^(NSD / 10) * Fs / 2

    Parameters
    ----------
    samples : np.ndarray
        Real DAC output samples.
    nsd_dbfs_hz : float or None
        Noise spectral density in dBFS/Hz. None = noiseless DAC.
    full_scale : float
        Signal value at DAC full scale.
    sampling_rate : float
        Sample rate of the samples in Hz (analog grid rate after 03-06).
    seed : int or None
        Random seed (repeatable results).

    Returns
    -------
    np.ndarray
        Samples with DAC noise, same length and units.
    """

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    # 2. Noiseless DAC
    if nsd_dbfs_hz is None:
        return samples.copy()

    check_number("Full scale", full_scale, "positive")

    check_number("Sampling rate", sampling_rate, "positive")

    # 3. Full-scale sine power (0 dBFS reference)
    p_full_scale = full_scale ** 2 / 2

    # 4. Noise power in the first Nyquist zone
    p_noise = p_full_scale * 10 ** (nsd_dbfs_hz / 10) * sampling_rate / 2

    # 5. Generate white Gaussian noise
    rng = np.random.default_rng(seed)
    noise = np.sqrt(p_noise) * rng.standard_normal(samples.size)

    # 6. Add noise
    return samples + noise
