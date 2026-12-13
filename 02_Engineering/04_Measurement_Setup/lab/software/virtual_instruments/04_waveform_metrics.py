"""04 Waveform metrics: amplitude statistics, clipping, alignment with a reference and sine fit."""

import numpy as np


# Peak-to-peak, RMS, extremes, DC and peak-to-average power ratio of a real waveform
def waveform_stats(samples: np.ndarray) -> dict:
    # 1. AC part for RMS and PAPR (DC reported on its own)
    dc = float(np.mean(samples))
    ac = samples - dc
    rms = float(np.sqrt(np.mean(ac ** 2)))

    # 2. Numbers
    return {
        "vpp": float(np.max(samples) - np.min(samples)),
        "vrms": rms,
        "vmax": float(np.max(samples)),
        "vmin": float(np.min(samples)),
        "dc": dc,
        "papr_db": float(20 * np.log10(np.max(np.abs(ac)) / rms)),
    }


# Share of samples (in %) at or beyond the limit, e.g. the DAC full scale or the scope ADC range
def clipping_ratio(samples: np.ndarray, low: float, high: float) -> float:
    clipped = np.count_nonzero((samples <= low) | (samples >= high))
    return float(100 * clipped / samples.size)


# Delay of a periodic reference that best matches the measured samples (cross-correlation + parabola)
def align_periodic(measured: np.ndarray, reference: np.ndarray) -> float:
    # 1. Circular cross-correlation over one period of the reference
    period = reference.size
    segment = measured[:period]
    correlation = np.real(np.fft.ifft(np.conj(np.fft.fft(segment)) * np.fft.fft(reference)))

    # 2. Integer peak and parabolic refinement (fractional samples)
    k = int(np.argmax(correlation))
    left = correlation[(k - 1) % period]
    middle = correlation[k]
    right = correlation[(k + 1) % period]
    curvature = left - 2 * middle + right
    fraction = 0.0 if curvature == 0 else 0.5 * (left - right) / curvature
    return k + fraction


# Periodic reference shifted by a fractional delay and repeated to the given length (exact for a loop)
def shifted_periodic(reference: np.ndarray, delay: float, length: int) -> np.ndarray:
    # 1. Fractional shift in the frequency domain: x[n + delay]
    period = reference.size
    frequencies = np.fft.fftfreq(period)
    shifted = np.real(np.fft.ifft(np.fft.fft(reference) * np.exp(2j * np.pi * frequencies * delay)))

    # 2. Repeat to the length of the measurement
    repeats = int(np.ceil(length / period))
    return np.tile(shifted, repeats)[:length]


# RMS difference between measured and reference samples, in their units and in % of the reference RMS
def waveform_rmse(measured: np.ndarray, reference: np.ndarray) -> dict:
    error = measured - reference
    rmse = float(np.sqrt(np.mean(error ** 2)))
    return {"rmse": rmse, "rmse_pct": float(100 * rmse / np.sqrt(np.mean(reference ** 2)))}


# Sine fit (IEEE 1057 three-parameter fit at the FFT peak frequency): frequency, amplitude, DC, SINAD
def sine_fit(samples: np.ndarray, sampling_rate: float) -> dict:
    # 1. Frequency: Hann-windowed FFT peak, refined by a parabola on the log magnitude
    spectrum = np.abs(np.fft.rfft((samples - np.mean(samples)) * np.hanning(samples.size)))
    k = int(np.argmax(spectrum[1:])) + 1
    left, middle, right = np.log(spectrum[k - 1:k + 2] + 1e-300)
    fraction = 0.5 * (left - right) / (left - 2 * middle + right)
    frequency = (k + fraction) * sampling_rate / samples.size

    # 2. Least squares fit of cos, sin and DC at that frequency
    t = np.arange(samples.size) / sampling_rate
    columns = np.column_stack([np.cos(2 * np.pi * frequency * t), np.sin(2 * np.pi * frequency * t),
                               np.ones(samples.size)])
    a, b, dc = np.linalg.lstsq(columns, samples, rcond=None)[0]
    residual = samples - columns @ np.array([a, b, dc])

    # 3. Amplitude and signal to noise-and-distortion ratio
    amplitude = float(np.hypot(a, b))
    sinad = 10 * np.log10((amplitude ** 2 / 2) / np.mean(residual ** 2))
    return {"frequency_hz": float(frequency), "amplitude_v": amplitude, "dc_v": float(dc),
            "sinad_db": float(sinad), "residual_rms_v": float(np.sqrt(np.mean(residual ** 2)))}


# Sine fit with the frequency as a fourth parameter (IEEE 1057 four-parameter fit), started from the 3-parameter fit
def sine_fit_4p(samples: np.ndarray, sampling_rate: float, iterations: int = 10) -> dict:
    # 1. Start: frequency and phasor of the three-parameter fit
    t = np.arange(samples.size) / sampling_rate
    omega = 2 * np.pi * sine_fit(samples, sampling_rate)["frequency_hz"]
    start = np.column_stack([np.cos(omega * t), np.sin(omega * t), np.ones(samples.size)])
    a, b, dc = np.linalg.lstsq(start, samples, rcond=None)[0]

    # 2. Gauss-Newton steps on cos, sin, DC and the frequency
    for _ in range(iterations):
        cos = np.cos(omega * t)
        sin = np.sin(omega * t)
        columns = np.column_stack([cos, sin, np.ones(samples.size), t * (-a * sin + b * cos)])
        a, b, dc, step = np.linalg.lstsq(columns, samples, rcond=None)[0]
        omega += step
        if abs(step) < 1e-12 * omega:
            break

    # 3. Final residual, amplitude, phase (of a cosine) and SINAD
    cos = np.cos(omega * t)
    sin = np.sin(omega * t)
    a, b, dc = np.linalg.lstsq(np.column_stack([cos, sin, np.ones(samples.size)]), samples, rcond=None)[0]
    residual = samples - (a * cos + b * sin + dc)
    amplitude = float(np.hypot(a, b))
    sinad = 10 * np.log10((amplitude ** 2 / 2) / np.mean(residual ** 2))
    return {"frequency_hz": float(omega / (2 * np.pi)), "amplitude_v": amplitude, "dc_v": float(dc),
            "phase_rad": float(np.arctan2(-b, a)), "sinad_db": float(sinad),
            "residual_rms_v": float(np.sqrt(np.mean(residual ** 2))), "residual": residual}
