"""04-01 Reconstruction filter: analog low-pass after the DAC (Butterworth, Bessel, Chebyshev I, elliptic)."""

import numpy as np
from scipy import signal

from validation import check_integer, check_number, check_optional_number, check_signal

FILTER_TYPES = ("butter", "bessel", "cheby1", "ellip")


def apply_reconstruction_filter(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    filter_type: str,
    order: int,
    cutoff_frequency: float,
    passband_ripple_db: float | None,
    stopband_attenuation_db: float | None
) -> np.ndarray:
    """
    Low-pass the DAC output like the reconstruction filter on the board.

    Keeps the signal and suppresses the DAC images at k * Fs +- f_IF.
    The analog filter (butter, bessel, cheby1, ellip) is made digital with the
    bilinear transform and pre-warped cutoff; causal, so the delay is real.
    Input must be a voltage: a current DAC needs the I/V stage of 03-08.

    Parameters
    ----------
    samples : np.ndarray
        DAC electrical output on the analog grid (03-08), in unit.
    unit : str
        Unit of samples; must be "V" ("A" is refused: set the DAC I/V conversion).
    sampling_rate : float
        Analog grid rate Fs_a in Hz.
    filter_type : str
        "butter", "bessel", "cheby1" or "ellip".
    order : int
        Filter order (number of poles).
    cutoff_frequency : float
        Cutoff in Hz: -3 dB for butter/bessel, passband edge for cheby1/ellip.
    passband_ripple_db : float or None
        Passband ripple in dB; cheby1 and ellip only, else None.
    stopband_attenuation_db : float or None
        Minimum stopband attenuation in dB; ellip only, else None.

    Returns
    -------
    np.ndarray
        Filtered voltage, V, same length (causal: includes the filter delay).
    """

    # 1. Input validation

    # 1.1 Samples
    check_signal(samples, "Samples", "real", require_finite=True)

    # 1.2 Physical unit: the filter works on a voltage
    if unit == "A":
        raise ValueError("Reconstruction filter input is a current (A): set the DAC I/V "
                         "conversion (transimpedance) so the filter sees a voltage.")
    if unit != "V":
        raise ValueError('Unit must be "V".')

    # 1.3 Sampling rate and cutoff frequency
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Cutoff frequency", cutoff_frequency, "positive")
    if cutoff_frequency >= sampling_rate / 2:
        raise ValueError("Cutoff frequency must be below the Nyquist frequency.")

    # 1.4 Filter type and order
    if filter_type not in FILTER_TYPES:
        raise ValueError(f"Filter type must be one of {FILTER_TYPES}.")
    check_integer("Filter order", order, 1)

    # 1.5 Ripple and attenuation values
    check_optional_number("Passband ripple", passband_ripple_db, "positive")
    check_optional_number("Stopband attenuation", stopband_attenuation_db, "positive")

    # 1.6 Parameters each filter type needs
    if filter_type in ("butter", "bessel"):
        if passband_ripple_db is not None or stopband_attenuation_db is not None:
            raise ValueError("Butterworth and Bessel take no ripple or attenuation (use None).")
    elif filter_type == "cheby1":
        if passband_ripple_db is None or stopband_attenuation_db is not None:
            raise ValueError("Chebyshev I needs the passband ripple only.")
    else:
        if passband_ripple_db is None or stopband_attenuation_db is None:
            raise ValueError("Elliptic needs both passband ripple and stopband attenuation.")
        if stopband_attenuation_db <= passband_ripple_db:
            raise ValueError("Stopband attenuation must exceed the passband ripple.")

    # 2. Filter design (bilinear transform, cutoff pre-warped to the analog value)
    if filter_type == "bessel":
        sos = signal.bessel(N=order, Wn=cutoff_frequency, btype="lowpass", norm="mag",
                            analog=False, fs=sampling_rate, output="sos")
    else:
        sos = signal.iirfilter(N=order, Wn=cutoff_frequency, rp=passband_ripple_db,
                               rs=stopband_attenuation_db, btype="lowpass", ftype=filter_type,
                               analog=False, fs=sampling_rate, output="sos")

    # 3. Causal filtering, like the real filter
    return signal.sosfilt(sos, samples)
