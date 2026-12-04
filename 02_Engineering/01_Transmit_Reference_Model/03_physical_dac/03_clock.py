"""03-02 Clock errors: white jitter and phase noise L(f) of the DAC update instants."""

import numpy as np

from validation import check_number, check_signal


def add_clock_jitter(
    samples: np.ndarray,
    clock_jitter_rms: float | None,
    sampling_rate: float,
    dac_jitter_rms: float | None,
    seed: int | None
) -> np.ndarray:
    """
    Add the error caused by white random jitter of the DAC clock.

    Oscillator and DAC jitter add as RMS:
        sigma_t = sqrt(clock^2 + dac^2),   dt_n ~ N(0, sigma_t)
    Every DAC step comes dt_n too early or late, which gives the error:
        e[n] = -(x[n] - x[n-1]) * dt_n * Fs

    Parameters
    ----------
    samples : np.ndarray
        Real DAC samples at the DAC rate.
    clock_jitter_rms : float or None
        Oscillator RMS jitter in s. None = ideal clock.
    sampling_rate : float
        DAC sample rate Fs in Hz.
    dac_jitter_rms : float or None
        DAC internal (aperture) RMS jitter in s. None = not given.
    seed : int or None
        Random seed (repeatable results).

    Returns
    -------
    np.ndarray
        Samples with jitter error, same length and units.
    """

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    for jitter in (clock_jitter_rms, dac_jitter_rms):
        if jitter is not None and (not np.isfinite(jitter) or jitter < 0):
            raise ValueError("Jitter must be a non-negative finite number.")

    # 2. Ideal clock and ideal DAC timing
    if clock_jitter_rms is None and dac_jitter_rms is None:
        return samples.copy()

    check_number("Sampling rate", sampling_rate, "positive")

    # 3. Total RMS jitter (independent sources add in power)
    jitter_rms = np.sqrt((clock_jitter_rms or 0.0) ** 2 + (dac_jitter_rms or 0.0) ** 2)

    # 4. Random timing error of every clock edge
    rng = np.random.default_rng(seed)
    time_errors = rng.normal(loc=0.0, scale=jitter_rms, size=samples.size)

    # 5. Size of every DAC step (output starts from mid-scale, 0)
    steps = np.diff(samples, prepend=0.0)

    # 6. Amplitude error of a late or early step
    amplitude_errors = -steps * time_errors * sampling_rate

    return samples + amplitude_errors


def add_clock_phase_noise(
    samples: np.ndarray,
    sampling_rate: float,
    offset_frequencies: np.ndarray | None,
    phase_noise_dbc_hz: np.ndarray | None,
    seed: int | None
) -> np.ndarray:
    """
    Add the error caused by the clock phase noise from the datasheet mask L(f).

    L(f) is interpolated in dB over log f and turned into a random phase with:
        S_phi(f) = 2 * 10^(L(f) / 10)
    The phase is a timing error that shifts the DAC steps as in 03-03:
        dt[n] = phi[n] / (2 pi Fs)

    Parameters
    ----------
    samples : np.ndarray
        Real DAC samples at the DAC rate.
    sampling_rate : float
        DAC clock = sample rate Fs in Hz.
    offset_frequencies : array or None
        Mask offsets in Hz, increasing. None = no phase noise.
    phase_noise_dbc_hz : array or None
        L(f) at these offsets in dBc/Hz.
    seed : int or None
        Random seed (repeatable results).

    Returns
    -------
    np.ndarray
        Samples with phase noise error, same length and units.
    """

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    # 2. Ideal clock bypass
    if offset_frequencies is None or phase_noise_dbc_hz is None:
        return samples.copy()

    offset_frequencies = np.asarray(offset_frequencies, dtype=float)
    phase_noise_dbc_hz = np.asarray(phase_noise_dbc_hz, dtype=float)

    if offset_frequencies.ndim != 1 or offset_frequencies.size == 0:
        raise ValueError("Offset frequencies must be a non-empty 1D array.")

    if phase_noise_dbc_hz.shape != offset_frequencies.shape:
        raise ValueError("Phase noise mask must have one value per offset frequency.")

    if np.any(offset_frequencies <= 0) or np.any(np.diff(offset_frequencies) <= 0):
        raise ValueError("Offset frequencies must be positive and increasing.")

    if not np.all(np.isfinite(phase_noise_dbc_hz)):
        raise ValueError("Phase noise values must be finite (dBc/Hz).")

    check_number("Sampling rate", sampling_rate, "positive")

    # 3. White Gaussian noise and its spectrum
    rng = np.random.default_rng(seed)
    white_spectrum = np.fft.rfft(rng.standard_normal(samples.size))

    # 4. L(f) on the positive FFT bins (linear in dB over log10(f))
    frequency_bins = np.fft.rfftfreq(samples.size, d=1 / sampling_rate)
    positive = frequency_bins > 0

    mask_dbc_hz = np.interp(
        np.log10(frequency_bins[positive]),
        np.log10(offset_frequencies),
        phase_noise_dbc_hz,
    )

    # 5. One-sided phase PSD in rad^2/Hz (DC bin stays 0)
    phase_psd = np.zeros_like(frequency_bins)
    phase_psd[positive] = 2 * 10 ** (mask_dbc_hz / 10)

    # 6. Shape the white noise into the clock phase phi[n]
    phase_spectrum = np.sqrt(phase_psd * sampling_rate / 2) * white_spectrum
    phase_noise = np.fft.irfft(phase_spectrum, n=samples.size)

    # 7. Clock phase -> timing error of every edge
    time_errors = phase_noise / (2 * np.pi * sampling_rate)

    # 8. Amplitude error of the late or early DAC steps (as in 03-03)
    steps = np.diff(samples, prepend=0.0)
    amplitude_errors = -steps * time_errors * sampling_rate

    return samples + amplitude_errors
