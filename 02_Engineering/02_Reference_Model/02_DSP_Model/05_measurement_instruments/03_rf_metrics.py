"""05-03 RF metrics: channel power in dBm, ACLR, harmonics and spurious (SFDR) from the analyzer PSD."""

import numpy as np

from validation import check_number


# Source: [DESIGN] input check (own)
def _check_psd(frequencies, psd_db_hz):
    """Raise if frequencies / PSD are not matching finite 1D arrays on a uniform grid."""
    for name, value in (("Frequencies", frequencies), ("PSD", psd_db_hz)):
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.size < 2:
            raise ValueError(f"{name} must be a 1D NumPy array with at least two points.")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain finite values.")
    if frequencies.shape != psd_db_hz.shape:
        raise ValueError("Frequencies and PSD must have the same length.")
    if not np.all(np.diff(frequencies) > 0):
        raise ValueError("Frequencies must be strictly increasing.")


# Source: [STD] TR 101 290 cl. 6.6 (power in (1 + a) Rs) | Req: DSP-005, MEAS-003
def band_power_db(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    low_frequency: float,
    high_frequency: float
) -> float:
    """
    Integrate the PSD over a frequency band, like the band power marker of an analyzer.

    The PSD is summed in linear units over the bins inside the band:
        P = 10 log10( sum 10^(PSD / 10) * df )
    The result keeps the reference of the PSD (dBFS/Hz -> dBFS, dBm/Hz -> dBm).

    Parameters
    ----------
    frequencies : np.ndarray
        Frequency grid of the PSD, Hz, uniform.
    psd_db_hz : np.ndarray
        PSD in dB/Hz (dBFS/Hz or dBm/Hz).
    low_frequency, high_frequency : float
        Band edges, Hz.

    Returns
    -------
    float
        Band power in dB (same reference as the PSD); -inf for an empty band.
    """

    # 1. Input validation
    _check_psd(frequencies, psd_db_hz)
    if not (np.isfinite(low_frequency) and np.isfinite(high_frequency)) or high_frequency <= low_frequency:
        raise ValueError("Band edges must be finite with high > low.")

    # 2. Bins inside the band
    band = (frequencies >= low_frequency) & (frequencies <= high_frequency)
    if not np.any(band):
        return -np.inf

    # 3. Integrate in linear units
    df = frequencies[1] - frequencies[0]
    return float(10 * np.log10(np.sum(10 ** (psd_db_hz[band] / 10)) * df))


# Source: [DERIVED] dBFS -> dBm at the load | Req: DSP-005
def dbfs_to_dbm(
    level_dbfs: np.ndarray | float,
    full_scale: float,
    load_impedance: float
) -> np.ndarray | float:
    """
    Convert dBFS (or dBFS/Hz) on the load into dBm (or dBm/Hz).

    0 dBFS is a sine with peak full_scale, its power in the load is:
        P_FS = full_scale^2 / (2 R_L)
    So every level only shifts by that power in dBm:
        L_dBm = L_dBFS + 10 log10(P_FS / 1 mW)

    Parameters
    ----------
    level_dbfs : np.ndarray or float
        Level or PSD in dBFS (dBFS/Hz).
    full_scale : float
        Peak voltage of a 0 dBFS sine on the load, V.
    load_impedance : float
        Load resistance, ohm.

    Returns
    -------
    np.ndarray or float
        Same values in dBm (dBm/Hz).
    """

    # 1. Input validation
    check_number("Full scale", full_scale, "positive")
    check_number("Load impedance", load_impedance, "positive")

    # 2. Power of a full-scale sine in dBm
    p_fs_dbm = 10 * np.log10(full_scale ** 2 / (2 * load_impedance) / 1e-3)

    # 3. Shift the levels
    return level_dbfs + p_fs_dbm


# Source: [DERIVED] ACLR in (1 + a) Rs channels | Req: DSP-007, DSP-008
def compute_aclr(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    channel_spacing: float
) -> dict:
    """
    Measure the adjacent channel leakage ratio (ACLR) of the channel against its neighbours.

    The channel power is integrated over the occupied bandwidth around fc:
        P_ch = band power [fc - BW/2, fc + BW/2]
    The same bandwidth one channel spacing lower and higher gives the
    neighbours; ACLR is how far they are below the channel:
        ACLR = P_ch - P_adjacent                    (dB, larger = better)

    Parameters
    ----------
    frequencies, psd_db_hz : np.ndarray
        Spectrum analyzer PSD (dBFS/Hz or dBm/Hz).
    center_frequency : float
        Channel centre fc, Hz.
    channel_bandwidth : float
        Measurement bandwidth of each channel, Hz ((1 + rolloff) * Rs).
    channel_spacing : float
        Distance between channel centres, Hz.

    Returns
    -------
    dict
        "channel_power" (dB, PSD reference), "aclr_lower", "aclr_upper" (dB).
    """

    # 1. Input validation
    _check_psd(frequencies, psd_db_hz)
    for name, value in (("Centre frequency", center_frequency),
                        ("Channel bandwidth", channel_bandwidth),
                        ("Channel spacing", channel_spacing)):
        check_number(name, value, "positive")
    if channel_spacing < channel_bandwidth:
        raise ValueError("Channel spacing must be at least the channel bandwidth.")
    if center_frequency - channel_spacing - channel_bandwidth / 2 < frequencies[0] or \
            center_frequency + channel_spacing + channel_bandwidth / 2 > frequencies[-1]:
        raise ValueError("Adjacent channels must lie inside the measured span.")

    # 2. Channel and adjacent channel powers
    half = channel_bandwidth / 2
    channel = band_power_db(frequencies, psd_db_hz, center_frequency - half, center_frequency + half)
    lower = band_power_db(frequencies, psd_db_hz, center_frequency - channel_spacing - half,
                          center_frequency - channel_spacing + half)
    upper = band_power_db(frequencies, psd_db_hz, center_frequency + channel_spacing - half,
                          center_frequency + channel_spacing + half)

    # 3. Ratios
    return {"channel_power": channel, "aclr_lower": channel - lower, "aclr_upper": channel - upper}


# Source: [DERIVED] harmonic levels from the PSD | Req: DSP-009
def compute_harmonics(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    orders: list
) -> dict:
    """
    Measure the harmonics of the modulated carrier relative to the channel power.

    The k-th harmonic of a signal of bandwidth BW sits at k fc and is k times wider:
        P_k = band power [k fc - k BW/2, k fc + k BW/2]
        HD_k = P_k - P_ch                           (dBc)
    Harmonics above the measured span are not reported (None).

    Parameters
    ----------
    frequencies, psd_db_hz : np.ndarray
        Spectrum analyzer PSD.
    center_frequency : float
        Carrier fc, Hz.
    channel_bandwidth : float
        Occupied bandwidth of the channel, Hz.
    orders : list
        Harmonic orders, integers >= 2 (e.g. [2, 3]).

    Returns
    -------
    dict
        Order -> level in dBc (None above the span).
    """

    # 1. Input validation
    _check_psd(frequencies, psd_db_hz)
    check_number("Centre frequency", center_frequency, "positive")
    check_number("Channel bandwidth", channel_bandwidth, "positive")
    if not isinstance(orders, (list, tuple)) or len(orders) == 0 or \
            not all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k >= 2 for k in orders):
        raise ValueError("Orders must be a non-empty list of integers >= 2.")

    # 2. Channel power (reference)
    half = channel_bandwidth / 2
    channel = band_power_db(frequencies, psd_db_hz, center_frequency - half, center_frequency + half)

    # 3. Every harmonic in its widened band
    result = {}
    for k in orders:
        low, high = k * (center_frequency - half), k * (center_frequency + half)
        result[k] = None if high > frequencies[-1] else \
            band_power_db(frequencies, psd_db_hz, low, high) - channel
    return result


# Source: [DERIVED] worst spur / SFDR from the PSD | Req: DSP-009, OUT-004
def compute_spurious(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    start_frequency: float
) -> dict:
    """
    Find the strongest spurious emission and the spurious-free dynamic range (SFDR).

    A window of one channel bandwidth slides over the whole span and its power
    is compared with the channel power, so tones and wide spurs (images,
    harmonics, DDS spurs) are measured the same way:
        spur(f) = band power [f - BW/2, f + BW/2] - P_ch      (dBc)
    The out-of-band domain fc +- 2.5 BW (ITU-R SM.329, covered by ACLR and the
    signal's own skirts) and everything below start_frequency (DC) are excluded.
        SFDR = -max spur(f)                                    (dB)

    Parameters
    ----------
    frequencies, psd_db_hz : np.ndarray
        Spectrum analyzer PSD.
    center_frequency : float
        Carrier fc, Hz.
    channel_bandwidth : float
        Occupied bandwidth of the channel = window width, Hz.
    start_frequency : float
        Lowest frequency searched, Hz.

    Returns
    -------
    dict
        "worst_dbc" (strongest spur, dBc), "frequency" (its window centre, Hz),
        "sfdr_db" (dB).
    """

    # 1. Input validation
    _check_psd(frequencies, psd_db_hz)
    check_number("Centre frequency", center_frequency, "positive")
    check_number("Channel bandwidth", channel_bandwidth, "positive")
    if not np.isfinite(start_frequency) or start_frequency < 0:
        raise ValueError("Start frequency must be non-negative and finite.")

    # 2. Channel power (reference)
    half = channel_bandwidth / 2
    channel = band_power_db(frequencies, psd_db_hz, center_frequency - half, center_frequency + half)

    # 3. Power in a sliding window of one channel bandwidth (cumulative sum)
    df = frequencies[1] - frequencies[0]
    width = max(1, int(round(channel_bandwidth / df)))
    linear = np.concatenate(([0.0], np.cumsum(10 ** (psd_db_hz / 10) * df)))
    window_power = linear[width:] - linear[:-width]
    window_center = frequencies[:len(window_power)] + (width - 1) * df / 2

    # 4. Search range: above start, window fully outside the out-of-band domain fc +- 2.5 BW
    excluded = np.abs(window_center - center_frequency) < 3 * channel_bandwidth
    allowed = (window_center - half >= start_frequency) & ~excluded
    if not np.any(allowed):
        raise ValueError("No frequency range left to search for spurious emissions.")

    # 5. Strongest window
    index = np.flatnonzero(allowed)[np.argmax(window_power[allowed])]
    worst = 10 * np.log10(window_power[index] + 1e-300) - channel
    return {"worst_dbc": float(worst), "frequency": float(window_center[index]), "sfdr_db": float(-worst)}
