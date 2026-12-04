"""03-02 Static DAC errors: HD2 / HD3 nonlinearity, offset and gain error (datasheet)."""

import numpy as np

from validation import check_number, check_signal


def apply_dac_nonlinearity(
    samples: np.ndarray,
    full_scale: float,
    hd2_dbc: float | None,
    hd3_dbc: float | None,
    test_level_dbfs: float
) -> np.ndarray:
    """
    Apply the static DAC nonlinearity from datasheet HD2 / HD3.

    The transfer curve is bent by a small square and cube term:
        y = FS * (u + a2 u^2 + a3 u^3),   u = x / FS
    a2 and a3 are chosen so a sine at the test level gives exactly HD2 and HD3.

    Parameters
    ----------
    samples : np.ndarray
        Real DAC samples.
    full_scale : float
        Signal value at DAC full scale.
    hd2_dbc, hd3_dbc : float or None
        2nd / 3rd harmonic distortion in dBc (negative). None = term off.
    test_level_dbfs : float
        Sine level of the datasheet HD spec in dBFS (<= 0).

    Returns
    -------
    np.ndarray
        Distorted samples, same length and units.
    """

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    for hd_dbc in (hd2_dbc, hd3_dbc):
        if hd_dbc is not None and (not np.isfinite(hd_dbc) or hd_dbc >= 0):
            raise ValueError("Harmonic distortion must be a negative finite value in dBc.")

    # 2. Linear DAC bypass
    if hd2_dbc is None and hd3_dbc is None:
        return samples.copy()

    check_number("Full scale", full_scale, "positive")

    if not np.isfinite(test_level_dbfs) or test_level_dbfs > 0:
        raise ValueError("Test level must be a finite value <= 0 dBFS.")

    # 3. Normalize to full scale
    normalized_samples = samples / full_scale

    # 4. Amplitude of the datasheet test sine
    test_amplitude = 10 ** (test_level_dbfs / 20)

    # 5. Polynomial coefficients from HD2 and HD3 (None = term off)
    a2 = 0.0 if hd2_dbc is None else 2 * 10 ** (hd2_dbc / 20) / test_amplitude
    a3 = 0.0 if hd3_dbc is None else 4 * 10 ** (hd3_dbc / 20) / test_amplitude ** 2

    # 6. Apply the transfer curve and scale back
    distorted_samples = full_scale * (
        normalized_samples
        + a2 * normalized_samples ** 2
        + a3 * normalized_samples ** 3
    )

    return distorted_samples


def apply_offset_gain_error(
    samples: np.ndarray,
    full_scale: float,
    offset_error_pct_fsr: float | None,
    gain_error_pct_fsr: float | None
) -> np.ndarray:
    """
    Apply the static offset and gain error of the DAC (datasheet, % FSR).

    The gain error scales the signal, the offset shifts it:
        y = (1 + gain / 100) * x + offset / 100 * FSR,   FSR = 2 * full_scale

    Parameters
    ----------
    samples : np.ndarray
        Real DAC samples.
    full_scale : float
        Signal value at DAC full scale.
    offset_error_pct_fsr : float or None
        Offset error in % FSR. None = no offset.
    gain_error_pct_fsr : float or None
        Gain error in % FSR. None = nominal gain.

    Returns
    -------
    np.ndarray
        Samples with offset and gain error, same length and units.
    """

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    for error_pct in (offset_error_pct_fsr, gain_error_pct_fsr):
        if error_pct is not None and not np.isfinite(error_pct):
            raise ValueError("Offset and gain error must be finite values in % FSR.")

    # 2. Ideal DAC bypass
    if offset_error_pct_fsr is None and gain_error_pct_fsr is None:
        return samples.copy()

    check_number("Full scale", full_scale, "positive")

    # 3. Full-scale range of the bipolar output
    fsr = 2 * full_scale

    # 4. Errors in signal units (None = no error)
    offset_error = 0.0 if offset_error_pct_fsr is None else offset_error_pct_fsr / 100 * fsr
    gain_error = 0.0 if gain_error_pct_fsr is None else gain_error_pct_fsr / 100

    # 5. Scaled and shifted transfer curve
    return (1 + gain_error) * samples + offset_error
