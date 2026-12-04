"""03-02 Static DAC nonlinearity: HD2 / HD3 from the datasheet SFDR."""

import numpy as np

from validation import check_number, check_signal


# Apply the static DAC nonlinearity from datasheet HD2 / HD3
def apply_dac_nonlinearity(
    samples: np.ndarray,
    full_scale: float,
    hd2_dbc: float | None,
    hd3_dbc: float | None,
    test_level_dbfs: float
) -> np.ndarray:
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
