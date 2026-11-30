"""05-02 Vector signal analyzer: IF demodulation, synchronization and EVM."""

import numpy as np

from validation import check_below_nyquist, check_number


# Source: [DESIGN] FFT convolution helper (own)
def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full linear convolution of x and h via FFT (same result as np.convolve)."""
    n_out = len(x) + len(h) - 1
    n_fft = 1 << int(np.ceil(np.log2(n_out)))
    return np.fft.ifft(np.fft.fft(x, n_fft) * np.fft.fft(h, n_fft))[:n_out]


# Source: [STD] TR 101 290 cl. 6.9 (MER), Annex C | Req: MEAS-001, DSP-003, DSP-004 | Impl: matched RRC, data-aided, integer delay (own)
def demodulate_if(
    samples: np.ndarray,
    rrc_coefficients: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float,
    samples_per_symbol: int,
    reference_symbols: np.ndarray
) -> tuple[np.ndarray, dict]:
    """
    Recover symbols from a real IF signal like a VSA in "known data" mode.

    Downconvert to baseband (factor 2 restores the amplitude):
        baseband[n] = 2 * x[n] * exp(-j 2 pi fc n / Fs)
    Matched-filter with the time-reversed RRC, then find the delay d that best
    matches the known symbols (coarse FFT search, then exact):
        |c[d]| = | sum_k matched[d + sps*k] * conj(ref[k]) |
    Correct gain and phase with one least-squares complex factor:
        g = sum(conj(rx) * ref) / sum(|rx|^2),   rx_corrected = g * rx
    Device gain = 1/|g|, phase = -angle(g). Timing to the nearest sample
    (1 % of a symbol); fractional delay and frequency offset are not corrected.

    Parameters
    ----------
    samples : np.ndarray
        Real IF samples (FPGA output or transmitter output).
    rrc_coefficients : np.ndarray
        Transmit RRC coefficients, length L.
    sampling_rate : float
        Sampling frequency Fs in Hz.
    intermediate_frequency : float
        Carrier frequency fc in Hz, 0 < fc < Fs / 2.
    samples_per_symbol : int
        Samples per symbol (Fs / Rs).
    reference_symbols : np.ndarray
        Known transmitted symbols (Es = 1), one per symbol to recover.

    Returns
    -------
    symbols : np.ndarray
        Recovered complex symbols after delay, gain and phase correction,
        same length as reference_symbols.
    sync : dict
        Measured "delay_samples" (int), "gain" (linear) and
        "phase_deg" (degrees) of the device under test.
    """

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
    }

    return g * received, sync


# Source: [STD] TR 101 290 Annex C.1 (EVM), cl. 6.9.2 (MER) | Req: DSP-003, DSP-004, MEAS-001
def compute_evm(received: np.ndarray, reference: np.ndarray) -> float:
    """
    Compute the RMS error vector magnitude in percent.

    Error power compared with reference power:
        EVM = sqrt( mean(|rx - ref|^2) / mean(|ref|^2) ) * 100 %

    Parameters
    ----------
    received : np.ndarray
        Received complex symbols (for example from demodulate_if).
    reference : np.ndarray
        Ideal transmitted symbols at the same scale, same length.

    Returns
    -------
    float
        RMS EVM in percent.
    """

    # 1. Input validation
    received = np.asarray(received)
    reference = np.asarray(reference)

    if received.size == 0 or received.shape != reference.shape:
        raise ValueError("Received and reference must be non-empty and have the same shape.")

    # 2. Error vector
    error = received - reference

    # 3. RMS EVM relative to the reference power
    return 100 * np.sqrt(np.mean(np.abs(error) ** 2) / np.mean(np.abs(reference) ** 2))
