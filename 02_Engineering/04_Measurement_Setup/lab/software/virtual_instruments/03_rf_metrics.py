"""03 RF metrics: channel power in dBm, ACLR, harmonics and spurious (SFDR) from the analyzer PSD."""

import numpy as np

from validation import check_number


# Raise if frequencies / PSD are not matching finite 1D arrays on a uniform grid
def _check_psd(frequencies, psd_db_hz):
    for name, value in (("Frequencies", frequencies), ("PSD", psd_db_hz)):
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.size < 2:
            raise ValueError(f"{name} must be a 1D NumPy array with at least two points.")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain finite values.")
    if frequencies.shape != psd_db_hz.shape:
        raise ValueError("Frequencies and PSD must have the same length.")
    if not np.all(np.diff(frequencies) > 0):
        raise ValueError("Frequencies must be strictly increasing.")


# Integrate the PSD over a frequency band, like the band power marker of an analyzer
def band_power_db(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    low_frequency: float,
    high_frequency: float
) -> float:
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


# Convert dBFS (or dBFS/Hz) on the load into dBm (or dBm/Hz)
def dbfs_to_dbm(
    level_dbfs: np.ndarray | float,
    full_scale: float,
    load_impedance: float
) -> np.ndarray | float:
    # 1. Input validation
    check_number("Full scale", full_scale, "positive")
    check_number("Load impedance", load_impedance, "positive")

    # 2. Power of a full-scale sine in dBm
    p_fs_dbm = 10 * np.log10(full_scale ** 2 / (2 * load_impedance) / 1e-3)

    # 3. Shift the levels
    return level_dbfs + p_fs_dbm


# Measure the adjacent channel leakage ratio (ACLR) of the channel against its neighbours
def compute_aclr(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    channel_spacing: float
) -> dict:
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


# Measure the harmonics of the modulated carrier relative to the channel power
def compute_harmonics(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    orders: list
) -> dict:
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


# Find the strongest spurious emission and the spurious-free dynamic range (SFDR)
def compute_spurious(
    frequencies: np.ndarray,
    psd_db_hz: np.ndarray,
    center_frequency: float,
    channel_bandwidth: float,
    start_frequency: float
) -> dict:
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


# Occupied bandwidth: the band around the carrier that holds the given share of the power (default 99 %)
def occupied_bandwidth(frequencies: np.ndarray, psd_db_hz: np.ndarray, center_frequency: float,
                       search_width: float, fraction: float = 0.99) -> dict:
    # 1. Linear power inside the search band around the carrier
    _check_psd(frequencies, psd_db_hz)
    inside = np.abs(frequencies - center_frequency) <= search_width / 2
    f = frequencies[inside]
    power = 10 ** (psd_db_hz[inside] / 10)

    # 2. Cumulative power; band edges where (1 - fraction) / 2 is left on each side
    cumulative = np.cumsum(power) / np.sum(power)
    low = f[np.searchsorted(cumulative, (1 - fraction) / 2)]
    high = f[np.searchsorted(cumulative, 1 - (1 - fraction) / 2)]

    # 3. Power centroid = measured carrier frequency
    centroid = np.sum(f * power) / np.sum(power)
    return {"bandwidth_hz": float(high - low), "centroid_hz": float(centroid)}
