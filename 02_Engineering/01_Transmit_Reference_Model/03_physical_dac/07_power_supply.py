"""03-07 DAC supply: +3V3 from the Pmod -> ferrite FB1 + 10 uF + 100 nF -> AVDD -> output via PSRR."""

import numpy as np

from validation import check_number, check_optional_number, check_signal

AVDD_RANGE_V = (2.7, 3.6)    # AD9744 AVDD operating range


# R_dc + (sL || R_ac); R_ac makes |sL || R_ac| = |Z| at 100 MHz (datasheet point)
def _ferrite_impedance(f, dcr_ohm, l_h, z100_ohm):
    wl = 2 * np.pi * 100e6 * l_h
    if z100_ohm >= wl:
        raise ValueError("Ferrite inductance too small for its 100 MHz impedance.")
    r_ac = wl * z100_ohm / np.sqrt(wl ** 2 - z100_ohm ** 2)
    sl = 1j * 2 * np.pi * np.asarray(f, float) * l_h
    return dcr_ohm + sl * r_ac / (sl + r_ac)


# Parallel decoupling capacitors, each C with series ESR and ESL
def _shunt_impedance(f, capacitors):
    s = 1j * 2 * np.pi * np.asarray(f, float)
    y = np.zeros_like(s)
    for c, esr, esl in capacitors:
        y = y + 1 / (esr + s * esl + 1 / (s * c))
    return 1 / y


# Transfer of a ripple on +3V3 to the AVDD pin through the ferrite and the decoupling
def supply_filter_response(
    frequencies: np.ndarray,
    ferrite_dcr_ohm: float,
    ferrite_l_h: float,
    ferrite_z100_ohm: float,
    capacitors: list
) -> np.ndarray:
    z_fb = _ferrite_impedance(frequencies, ferrite_dcr_ohm, ferrite_l_h, ferrite_z100_ohm)
    z_c = _shunt_impedance(frequencies, capacitors)
    return z_c / (z_fb + z_c)


# Feed the supply of the DAC board through to the DAC output
def apply_supply_ripple(
    samples: np.ndarray,
    full_scale: float,
    sampling_rate: float,
    supply_v: float,
    load_a: float,
    ripple_v: float | None,
    ripple_hz: float | None,
    psrr_pct_fsr_per_v: float,
    ferrite_dcr_ohm: float,
    ferrite_l_h: float,
    ferrite_z100_ohm: float,
    capacitors: list
) -> dict:
    # 1. Input validation

    # 1.1 Signal and scaling
    check_signal(samples, "Samples", "real", require_finite=True)
    check_number("Full scale", full_scale, "positive")
    check_number("Sampling rate", sampling_rate, "positive")

    # 1.2 Supply and ferrite
    check_number("Supply voltage", supply_v, "positive")
    check_number("Load current", load_a, "non-negative")
    check_number("PSRR", psrr_pct_fsr_per_v, "non-negative")
    check_number("Ferrite DCR", ferrite_dcr_ohm, "non-negative")
    check_number("Ferrite inductance", ferrite_l_h, "positive")
    check_number("Ferrite impedance", ferrite_z100_ohm, "positive")
    if 2 * np.pi * 100e6 * ferrite_l_h <= ferrite_z100_ohm:
        raise ValueError("Ferrite inductance too small for its 100 MHz impedance.")
    if not capacitors:
        raise ValueError("At least one decoupling capacitor is needed.")
    for c in capacitors:
        if len(c) != 3 or c[0] <= 0 or c[1] < 0 or c[2] < 0:
            raise ValueError("Each capacitor is (C > 0, ESR >= 0, ESL >= 0).")

    # 1.3 Ripple: both values or none
    check_optional_number("Ripple amplitude", ripple_v, "non-negative")
    check_optional_number("Ripple frequency", ripple_hz, "positive")
    if (ripple_v is None) != (ripple_hz is None):
        raise ValueError("Give ripple amplitude and frequency together (or both None).")
    if ripple_hz is not None and ripple_hz >= sampling_rate / 2:
        raise ValueError("Ripple frequency must be below the Nyquist frequency.")

    # 2. DC level at the AVDD pin
    avdd = supply_v - load_a * ferrite_dcr_ohm
    if not AVDD_RANGE_V[0] <= avdd <= AVDD_RANGE_V[1]:
        raise ValueError(f"AVDD {avdd:.3f} V is outside the AD9744 range {AVDD_RANGE_V} V.")

    # 3. Ripple through the supply filter and the DAC PSRR
    if ripple_v is None or ripple_v == 0:
        return {"signal": samples, "avdd_v": avdd, "avdd_ripple_v": 0.0, "error_dbfs": None}
    h = supply_filter_response(np.array([ripple_hz]), ferrite_dcr_ohm, ferrite_l_h, ferrite_z100_ohm,
                               capacitors)[0]
    pin = ripple_v * abs(h)
    amp = psrr_pct_fsr_per_v / 100 * 2 * full_scale * pin
    t = np.arange(samples.size) / sampling_rate
    error = amp * np.sin(2 * np.pi * ripple_hz * t + np.angle(h))
    error_dbfs = None
    if amp > 0:
        error_dbfs = float(20 * np.log10(amp / full_scale))
    return {"signal": samples + error, "avdd_v": avdd, "avdd_ripple_v": pin, "error_dbfs": error_dbfs}
