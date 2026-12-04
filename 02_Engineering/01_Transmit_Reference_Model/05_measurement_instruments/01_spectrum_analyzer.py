"""05-01 Spectrum analyzer: FFT amplitude spectrum."""

import numpy as np

from validation import check_number, check_signal


# Compute the normalized two-sided amplitude spectrum in dB
def compute_spectrum(
    samples: np.ndarray,
    sampling_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    # 1. Input validation
    check_signal(samples, "Samples", "numeric", require_finite=True)

    check_number("Sampling rate", sampling_rate, "positive")

    # 2. Compute FFT
    N = len(samples)
    X = np.fft.fft(samples)

    # 3. Generate frequency bins
    frequencies = np.fft.fftfreq(N, d=1 / sampling_rate)

    # 4. Shift frequencies and FFT coefficients
    frequencies = np.fft.fftshift(frequencies)
    X = np.fft.fftshift(X)

    # 5. Calculate normalized magnitude
    magnitude = np.abs(X) / N

    # 6. Convert magnitude to dB
    magnitude_db = 20 * np.log10(
        np.maximum(magnitude, np.finfo(float).tiny)
    )

    return frequencies, magnitude_db


# Measure the one-sided PSD like a spectrum analyzer
def compute_psd(
    samples: np.ndarray,
    sampling_rate: float,
    rbw: float,
    reference_level: float
) -> tuple[np.ndarray, np.ndarray]:
    # 1. Input validation
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D NumPy array.")
    if np.iscomplexobj(samples):
        raise TypeError("Samples must be real.")
    for name, value in (("Sampling rate", sampling_rate), ("RBW", rbw),
                        ("Reference level", reference_level)):
        check_number(name, value, "positive")

    # 2. Segment length from the RBW (Hann ENBW = 1.5 bins), power of two
    segment = 1 << int(np.ceil(np.log2(1.5 * sampling_rate / rbw)))
    segment = min(segment, 1 << int(np.floor(np.log2(samples.size))))
    window = np.hanning(segment)
    step = segment // 2
    starts = np.arange(0, samples.size - segment + 1, step)

    # 3. Averaged periodogram (Welch), one-sided
    power = np.zeros(segment // 2 + 1)
    for start in starts:
        spectrum = np.fft.rfft(samples[start:start + segment] * window)
        power += np.abs(spectrum) ** 2
    psd = power / starts.size / (sampling_rate * np.sum(window ** 2))
    psd[1:-1] *= 2

    # 4. dBFS/Hz relative to a full-scale sine (power reference_level^2 / 2)
    frequencies = np.fft.rfftfreq(segment, d=1 / sampling_rate)
    psd_dbfs_hz = 10 * np.log10(np.maximum(psd / (reference_level ** 2 / 2), 1e-30))

    return frequencies, psd_dbfs_hz
