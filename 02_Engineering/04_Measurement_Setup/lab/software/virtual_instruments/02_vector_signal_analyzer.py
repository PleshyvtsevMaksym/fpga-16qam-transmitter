"""02 Vector signal analyzer: IF demodulation, synchronization and EVM."""

import numpy as np

from validation import check_below_nyquist, check_number


# Full linear convolution of x and h via FFT (same result as np.convolve)
def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n_out = len(x) + len(h) - 1
    n_fft = 1 << int(np.ceil(np.log2(n_out)))
    return np.fft.ifft(np.fft.fft(x, n_fft) * np.fft.fft(h, n_fft))[:n_out]


# Recover symbols from a real IF signal like a VSA in "known data" mode
def demodulate_if(
    samples: np.ndarray,
    rrc_coefficients: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float,
    samples_per_symbol: int,
    reference_symbols: np.ndarray
) -> tuple[np.ndarray, dict]:
    # 1. Input validation
    samples = np.asarray(samples)
    rrc_coefficients = np.asarray(rrc_coefficients)
    reference_symbols = np.asarray(reference_symbols)

    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D array.")

    if np.iscomplexobj(samples):
        raise ValueError("IF samples must be real.")

    if rrc_coefficients.ndim != 1 or rrc_coefficients.size == 0:
        raise ValueError("RRC coefficients must be a non-empty 1D array.")

    if reference_symbols.ndim != 1 or reference_symbols.size == 0:
        raise ValueError("Reference symbols must be a non-empty 1D array.")

    check_number("Sampling rate", sampling_rate, "positive")

    check_below_nyquist("Intermediate frequency", intermediate_frequency, sampling_rate)

    if samples_per_symbol < 1:
        raise ValueError("Samples per symbol must be positive.")

    num_symbols = reference_symbols.size
    frame_length = samples_per_symbol * (num_symbols - 1) + 1

    # 2. Downconversion to baseband (x2 restores the amplitude)
    n = np.arange(len(samples))
    baseband = 2 * samples * np.exp(
        -1j * 2 * np.pi * (intermediate_frequency / sampling_rate) * n
    )

    # 3. Matched filter: time-reversed transmit RRC
    matched = _fft_convolve(baseband, rrc_coefficients[::-1])

    if len(matched) < frame_length:
        raise ValueError("Signal is too short for the number of reference symbols.")

    # 4. Timing and frame sync: cross-correlation with the known symbols.
    #    Coarse search on a decimated grid (>= 8 samples per symbol, the matched
    #    output is band-limited), then exact search around the coarse peak.
    max_delay = len(matched) - frame_length
    step = max(d for d in range(1, samples_per_symbol + 1)
               if samples_per_symbol % d == 0 and samples_per_symbol // d >= 8) \
        if samples_per_symbol >= 8 else 1
    coarse = matched[::step]
    coarse_sps = samples_per_symbol // step
    coarse_frame = coarse_sps * (num_symbols - 1) + 1
    reference_train = np.zeros(coarse_frame, dtype=complex)
    reference_train[::coarse_sps] = reference_symbols

    n_fft = 1 << int(np.ceil(np.log2(len(coarse) + coarse_frame)))
    correlation = np.fft.ifft(
        np.fft.fft(coarse, n_fft) * np.conj(np.fft.fft(reference_train, n_fft))
    )
    coarse_delay = step * int(np.argmax(np.abs(correlation[:(max_delay // step) + 1])))

    candidates = np.arange(max(0, coarse_delay - step), min(max_delay, coarse_delay + step) + 1)
    symbol_positions = samples_per_symbol * np.arange(num_symbols)
    fine = [np.abs(np.vdot(reference_symbols, matched[d + symbol_positions])) for d in candidates]
    delay = int(candidates[int(np.argmax(fine))])

    # 5. One sample per symbol at the found delay
    received = matched[delay + samples_per_symbol * np.arange(num_symbols)]

    # 6. Gain and phase correction (complex least squares)
    g = np.sum(np.conj(received) * reference_symbols) / np.sum(np.abs(received) ** 2)

    sync = {
        "delay_samples": delay,
        "gain": float(1 / np.abs(g)),
        "phase_deg": float(-np.degrees(np.angle(g))),
        "matched": g * matched,     # corrected matched-filter output, for eye diagrams
    }

    return g * received, sync


# Compute the RMS error vector magnitude in percent
def compute_evm(received: np.ndarray, reference: np.ndarray) -> float:
    # 1. Input validation
    received = np.asarray(received)
    reference = np.asarray(reference)

    if received.size == 0 or received.shape != reference.shape:
        raise ValueError("Received and reference must be non-empty and have the same shape.")

    # 2. Error vector
    error = received - reference

    # 3. RMS EVM relative to the reference power
    return 100 * np.sqrt(np.mean(np.abs(error) ** 2) / np.mean(np.abs(reference) ** 2))


# Modulation error ratio in dB (TR 101 290 cl. 6.9.2): reference power over error power
def compute_mer(received: np.ndarray, reference: np.ndarray) -> float:
    error = received - reference
    return float(10 * np.log10(np.sum(np.abs(reference) ** 2) / np.sum(np.abs(error) ** 2)))


# Magnitude error, phase error and the largest error vector of corrected symbols
def error_components(received: np.ndarray, reference: np.ndarray) -> dict:
    # 1. Reference RMS level, the base of every percentage
    reference_rms = np.sqrt(np.mean(np.abs(reference) ** 2))

    # 2. Magnitude and phase of every symbol against its reference point
    magnitude_error = np.abs(received) - np.abs(reference)
    phase_error = np.angle(received * np.conj(reference))
    error = np.abs(received - reference)

    return {
        "magnitude_error_pct": float(100 * np.sqrt(np.mean(magnitude_error ** 2)) / reference_rms),
        "phase_error_deg": float(np.degrees(np.sqrt(np.mean(phase_error ** 2)))),
        "max_evm_pct": float(100 * np.max(error) / reference_rms),
        "error_magnitude_pct": 100 * error / reference_rms,
    }


# Origin offset, amplitude imbalance and quadrature error (TR 101 290 cl. 6.9.4 - 6.9.6) from a linear fit
def iq_impairments(received: np.ndarray, reference: np.ndarray) -> dict:
    # 1. Fit rx_I = aI*I + bI*Q + cI and rx_Q = bQ*I + aQ*Q + cQ (least squares)
    columns = np.column_stack([reference.real, reference.imag, np.ones(reference.size)])
    fit_i = np.linalg.lstsq(columns, received.real, rcond=None)[0]
    fit_q = np.linalg.lstsq(columns, received.imag, rcond=None)[0]

    # 2. Where the I and Q unit vectors land
    i_axis = np.array([fit_i[0], fit_q[0]])
    q_axis = np.array([fit_i[1], fit_q[1]])
    gain_i = np.linalg.norm(i_axis)
    gain_q = np.linalg.norm(q_axis)
    angle = np.degrees(np.arctan2(i_axis[0] * q_axis[1] - i_axis[1] * q_axis[0], np.dot(i_axis, q_axis)))

    # 3. Origin offset relative to the reference RMS level
    reference_rms = np.sqrt(np.mean(np.abs(reference) ** 2))
    origin = abs(fit_i[2] + 1j * fit_q[2])

    return {
        "amplitude_imbalance_pct": float(100 * (gain_i / gain_q - 1)),
        "quadrature_error_deg": float(angle - 90),
        "origin_offset_db": float(20 * np.log10(max(origin, 1e-12) / reference_rms)),
    }


# Carrier frequency offset, phase drift and phase jitter from the phase error of each symbol
def estimate_cfo(received: np.ndarray, reference: np.ndarray, symbol_rate: float) -> dict:
    # 1. Phase of every symbol against its reference, unwrapped
    phase = np.unwrap(np.angle(received * np.conj(reference)))
    index = np.arange(phase.size)

    # 2. Straight line: slope = frequency offset, rest = jitter
    slope, offset = np.polyfit(index, phase, 1)
    residual = phase - (slope * index + offset)

    return {
        "cfo_hz": float(slope * symbol_rate / (2 * np.pi)),
        "phase_drift_deg": float(np.degrees(slope * (phase.size - 1))),
        "phase_jitter_deg": float(np.degrees(np.std(residual))),
    }


# Fractional timing offset (in symbols) around the found delay: parabola through 3 correlation values
def timing_offset(matched: np.ndarray, delay: int, samples_per_symbol: int, reference: np.ndarray) -> float:
    # 1. Correlation with the reference at delay - 1, delay, delay + 1
    positions = samples_per_symbol * np.arange(reference.size)
    values = []
    for shift in (-1, 0, 1):
        start = max(delay + shift, 0)
        values.append(abs(np.vdot(reference, matched[start + positions])))

    # 2. Vertex of the parabola, in samples, then in symbols
    left, middle, right = values
    curvature = left - 2 * middle + right
    fraction = 0.0 if curvature == 0 else 0.5 * (left - right) / curvature
    return float(fraction / samples_per_symbol)


# Eye traces: windows of two symbols around every symbol instant of the matched-filter output
def eye_traces(matched: np.ndarray, delay: int, samples_per_symbol: int, num_traces: int,
               points_per_symbol: int) -> tuple[np.ndarray, np.ndarray]:
    # 1. Sample positions inside one window (-1 ... +1 symbol), at most points_per_symbol per symbol
    step = max(1, samples_per_symbol // points_per_symbol)
    offsets = np.arange(-samples_per_symbol, samples_per_symbol + 1, step)
    time = offsets / samples_per_symbol

    # 2. One window per symbol, skipping the first symbol so every window lies inside the record
    traces = []
    for k in range(1, num_traces + 1):
        centre = delay + k * samples_per_symbol
        if centre + offsets[-1] >= matched.size:
            break
        traces.append(matched[centre + offsets])
    return time, np.array(traces)


# Vertical eye opening of one axis in % of the ideal level spacing (100 % = fully open, <= 0 = closed)
def _axis_opening(received: np.ndarray, reference: np.ndarray) -> float:
    # 1. Ideal levels on this axis, smallest first
    levels = np.unique(np.round(reference, 9))
    spacing = levels[1] - levels[0]

    # 2. Smallest gap between neighbouring level clouds
    smallest = np.inf
    for k in range(len(levels) - 1):
        top_of_lower = np.max(received[np.isclose(reference, levels[k])])
        bottom_of_upper = np.min(received[np.isclose(reference, levels[k + 1])])
        smallest = min(smallest, bottom_of_upper - top_of_lower)
    return float(100 * smallest / spacing)


# Vertical eye opening of I and Q at the symbol instants
def eye_opening(received: np.ndarray, reference: np.ndarray) -> dict:
    return {"I": _axis_opening(received.real, reference.real),
            "Q": _axis_opening(received.imag, reference.imag)}
