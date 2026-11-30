"""04-06 Transformer: differential DAC output to single-ended 50 ohm output (DSP-014, Coilcraft SWB1010)."""

import numpy as np
from scipy import signal

from validation import check_number, check_optional_number, check_signal


# Source: [DS] Coilcraft SWB1010 1:1 | Req: DSP-014
def apply_transformer(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    turns_ratio: float,
    insertion_loss_db: float | None,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> dict:
    """
    Pass the differential voltage of the I/V resistors through a 1:N transformer.

    The transformer turns the differential voltage into a single-ended one and
    scales it by the turns ratio:
        v_out = N * v_diff
    Its copper and core losses lower the level by the datasheet insertion loss:
        v_out = N * v_diff * 10^(-IL / 20)
    The magnetising inductance blocks DC, so the transformer is a first-order
    high-pass with its -3 dB corner f_L from the datasheet:
        H(f) = j f / f_L / (1 + j f / f_L)
    Leakage inductance and winding capacitance limit the top end; the SWB1010
    datasheet gives a -3 dB corner f_H = 100 MHz, a first-order low-pass:
        H(f) = 1 / (1 + j f / f_H)
    It matters little for the signal (5 MHz) but adds about 1 dB at the
    45 / 55 MHz images. The SWB1010 datasheet has no insertion loss; params
    derive it from the winding DCR in the 50 / 50 ohm loop (0.06 dB).

    Parameters
    ----------
    samples : np.ndarray
        Differential voltage across the I/V resistors (03-08), V.
    unit : str
        Unit of samples; must be "V".
    sampling_rate : float
        Sample rate of the analog grid Fs_a, Hz.
    turns_ratio : float
        Secondary / primary voltage ratio N (1 = 1:1), V/V.
    insertion_loss_db : float or None
        Mid-band insertion loss, dB (>= 0); None = lossless.
    low_corner_hz : float or None
        -3 dB low-frequency corner, Hz; None = no high-pass (DC passes).
    high_corner_hz : float or None
        -3 dB high-frequency corner, Hz; None = no low-pass.

    Returns
    -------
    dict
        "output" (single-ended voltage, V), "gain" (N * 10^(-IL/20), V/V),
        "low_corner_hz", "high_corner_hz" (Hz or None).
    """

    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Transformer input must be a voltage (unit "V").')

    # 1.2 Sampling rate and turns ratio
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Turns ratio", turns_ratio, "positive")

    # 1.3 Loss and corner frequencies
    check_optional_number("Insertion loss", insertion_loss_db, "non-negative")
    check_optional_number("Low corner frequency", low_corner_hz, "positive")
    check_optional_number("High corner frequency", high_corner_hz, "positive")
    if high_corner_hz is not None and high_corner_hz >= sampling_rate / 2:
        raise ValueError("High corner frequency must be below the Nyquist frequency.")
    if low_corner_hz is not None and high_corner_hz is not None and low_corner_hz >= high_corner_hz:
        raise ValueError("Low corner must be below the high corner.")

    # 2. Mid-band gain: turns ratio and insertion loss
    gain = turns_ratio * (1.0 if insertion_loss_db is None else 10 ** (-insertion_loss_db / 20))
    output = gain * np.asarray(samples, dtype=float)

    # 3. Low end: first-order high-pass of the magnetising inductance (bilinear, pre-warped)
    if low_corner_hz is not None:
        b, a = signal.butter(1, low_corner_hz, btype="highpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    # 4. High end: first-order low-pass of leakage inductance / winding capacitance
    if high_corner_hz is not None:
        b, a = signal.butter(1, high_corner_hz, btype="lowpass", fs=sampling_rate)
        output = signal.lfilter(b, a, output)

    return {"output": output, "gain": gain, "low_corner_hz": low_corner_hz, "high_corner_hz": high_corner_hz}


# Source: [DS] Coilcraft SWB1010 (insertion loss, 5 kHz ... 100 MHz) | Req: DSP-014
def transformer_response(
    frequencies: np.ndarray,
    turns_ratio: float,
    insertion_loss_db: float | None,
    low_corner_hz: float | None,
    high_corner_hz: float | None
) -> np.ndarray:
    """
    Analog frequency response of the transformer model (same formulas as apply_transformer).

    The mid-band gain is the turns ratio less the insertion loss; the magnetising
    inductance gives the high-pass and the leakage the low-pass:
        H(f) = N * 10^(-IL/20) * (j f / f_L) / (1 + j f / f_L) * 1 / (1 + j f / f_H)

    Parameters
    ----------
    frequencies : np.ndarray
        Frequencies in Hz.
    turns_ratio, insertion_loss_db, low_corner_hz, high_corner_hz
        As in apply_transformer (None = that part ideal).

    Returns
    -------
    np.ndarray
        Complex H(f).
    """

    f = np.asarray(frequencies, dtype=float)
    h = np.full(f.shape, turns_ratio * (1.0 if insertion_loss_db is None else 10 ** (-insertion_loss_db / 20)),
                dtype=complex)
    if low_corner_hz is not None:
        h *= (1j * f / low_corner_hz) / (1 + 1j * f / low_corner_hz)
    if high_corner_hz is not None:
        h *= 1 / (1 + 1j * f / high_corner_hz)
    return h
