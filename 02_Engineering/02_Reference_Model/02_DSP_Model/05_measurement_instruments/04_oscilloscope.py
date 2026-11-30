"""05-04 Oscilloscope: capture of the load voltage by a lab scope (bandwidth, sample rate, 8-bit ADC, noise) and waveform measurements."""

import numpy as np
from scipy import signal

from validation import check_integer, check_number, check_signal


# Source: [LAB] scope settings (bandwidth, 8-bit ADC, noise) [ASSUMPTION] | Req: MEAS-006
def capture_oscilloscope(
    samples: np.ndarray,
    sampling_rate: float,
    bandwidth: float,
    scope_sampling_rate: float,
    vertical_range: float,
    adc_bits: int,
    noise_rms: float,
    record_length: int | None,
    seed: int | None
) -> dict:
    """
    Capture the load voltage like a digital oscilloscope.

    The front end limits the bandwidth with a near-Gaussian response
    (4th-order Bessel, -3 dB at the scope bandwidth), then adds its own noise:
        v_fe = Bessel_BW(v) + n,   n ~ N(0, noise_rms)
    The ADC takes every k-th sample and quantizes the screen range:
        k = Fs_a / Fs_scope,   LSB = vertical_range / 2^N
    Values beyond the screen (+- vertical_range / 2) are clipped, as on a
    real scope ("overrange"). Only the first record_length points are kept.

    Parameters
    ----------
    samples : np.ndarray
        Voltage on the load (04 output), V, on the analog grid.
    sampling_rate : float
        Analog grid rate Fs_a, Hz.
    bandwidth : float
        Scope -3 dB bandwidth, Hz (below Fs_a / 2).
    scope_sampling_rate : float
        Scope sample rate, Hz; Fs_a must be an integer multiple of it.
    vertical_range : float
        Full screen height, V (8 divisions * V/div), centred on 0 V.
    adc_bits : int
        Vertical resolution of the scope ADC, bits (typically 8).
    noise_rms : float
        Front-end noise of the scope at this V/div, V RMS (0 = none).
    record_length : int or None
        Points kept; None = whole signal.
    seed : int or None
        Random seed of the scope noise.

    Returns
    -------
    dict
        "time" (s), "voltage" (captured samples, V), "sampling_rate" (Hz),
        "lsb" (V), "clipped_samples" (int).
    """

    # 1. Input validation

    # 1.1 Samples
    check_signal(samples, "Samples", "real", require_finite=True)

    # 1.2 Rates and bandwidth
    for name, value in (("Sampling rate", sampling_rate), ("Bandwidth", bandwidth),
                        ("Scope sampling rate", scope_sampling_rate),
                        ("Vertical range", vertical_range)):
        check_number(name, value, "positive")
    if bandwidth >= sampling_rate / 2:
        raise ValueError("Scope bandwidth must be below Fs_a / 2 of the simulation grid.")
    step = int(round(sampling_rate / scope_sampling_rate))
    if step < 1 or not np.isclose(step * scope_sampling_rate, sampling_rate):
        raise ValueError("Fs_a must be an integer multiple of the scope sampling rate.")

    # 1.3 ADC, noise and record length
    check_integer("ADC bits", adc_bits, 1)
    check_number("Noise RMS", noise_rms, "non-negative")
    if record_length is not None:
        check_integer("Record length", record_length, 1)

    # 2. Front-end bandwidth: 4th-order Bessel (near-Gaussian step response, no overshoot)
    sos = signal.bessel(N=4, Wn=bandwidth, btype="lowpass", norm="mag",
                        analog=False, fs=sampling_rate, output="sos")
    front_end = signal.sosfilt(sos, samples)

    # 3. Front-end noise
    rng = np.random.default_rng(seed)
    front_end = front_end + noise_rms * rng.standard_normal(front_end.size)

    # 4. Sampling at the scope rate and record length
    sampled = front_end[::step]
    if record_length is not None:
        sampled = sampled[:record_length]

    # 5. ADC: clip to the screen and quantize
    half = vertical_range / 2
    lsb = vertical_range / 2 ** adc_bits
    clipped = int(np.count_nonzero(np.abs(sampled) > half))
    codes = np.clip(np.round(sampled / lsb), -2 ** (adc_bits - 1), 2 ** (adc_bits - 1) - 1)
    voltage = codes * lsb

    return {
        "time": np.arange(voltage.size) / scope_sampling_rate,
        "voltage": voltage,
        "sampling_rate": float(scope_sampling_rate),
        "lsb": float(lsb),
        "clipped_samples": clipped,
    }


# Source: [LAB] automatic scope measurements (Vpp, Vrms, ...) | Req: MEAS-006
def compute_waveform_metrics(voltage: np.ndarray) -> dict:
    """
    Measure the waveform like the automatic measurements of a scope.

    Mean, peak-to-peak and AC RMS of the record, and the crest factor:
        Vrms = sqrt(mean((v - mean(v))^2))
        crest factor = 20 log10(max|v - mean| / Vrms)        (= PAPR in dB)

    Parameters
    ----------
    voltage : np.ndarray
        Captured scope record, V.

    Returns
    -------
    dict
        "mean", "vpp", "vrms" (V), "crest_factor_db" (dB).
    """

    # 1. Input validation
    if not isinstance(voltage, np.ndarray) or voltage.ndim != 1 or voltage.size < 2:
        raise ValueError("Voltage must be a 1D NumPy array with at least two points.")
    if not np.all(np.isfinite(voltage)):
        raise ValueError("Voltage must contain finite values.")

    # 2. Automatic measurements
    mean = float(np.mean(voltage))
    ac = voltage - mean
    vrms = float(np.sqrt(np.mean(ac ** 2)))
    if vrms == 0:
        raise ValueError("Voltage must not be constant.")
    return {
        "mean": mean,
        "vpp": float(np.max(voltage) - np.min(voltage)),
        "vrms": vrms,
        "crest_factor_db": float(20 * np.log10(np.max(np.abs(ac)) / vrms)),
    }
