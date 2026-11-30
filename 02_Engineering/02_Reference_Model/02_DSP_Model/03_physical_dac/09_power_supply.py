"""03-09 DAC supply: +3V3 from the Pmod -> ferrite FB1 + 10 uF + 100 nF -> AVDD -> output via PSRR."""

import numpy as np

from validation import check_number, check_optional_number, check_signal

AVDD_RANGE_V = (2.7, 3.6)    # AD9744 AVDD operating range


# Source: [DS] BLM18PG221SN1D (DCR, |Z| at 100 MHz) | Req: PWR-002
def _ferrite_impedance(f, dcr_ohm, l_h, z100_ohm):
    """R_dc + (sL || R_ac); R_ac makes |sL || R_ac| = |Z| at 100 MHz (datasheet point)."""
    wl = 2 * np.pi * 100e6 * l_h
    if z100_ohm >= wl:
        raise ValueError("Ferrite inductance too small for its 100 MHz impedance.")
    r_ac = wl * z100_ohm / np.sqrt(wl ** 2 - z100_ohm ** 2)
    sl = 1j * 2 * np.pi * np.asarray(f, float) * l_h
    return dcr_ohm + sl * r_ac / (sl + r_ac)


# Source: [DS] decoupling capacitors (C, ESR, ESL) | Req: PWR-002
def _shunt_impedance(f, capacitors):
    """Parallel decoupling capacitors, each C with series ESR and ESL."""
    s = 1j * 2 * np.pi * np.asarray(f, float)
    y = np.zeros_like(s)
    for c, esr, esl in capacitors:
        y = y + 1 / (esr + s * esl + 1 / (s * c))
    return 1 / y


# Source: [SCH] FB1 + C1 + C2 supply filter | Req: PWR-001, PWR-002
def supply_filter_response(
    frequencies: np.ndarray,
    ferrite_dcr_ohm: float,
    ferrite_l_h: float,
    ferrite_z100_ohm: float,
    capacitors: list
) -> np.ndarray:
    """
    Transfer of a ripple on +3V3 to the AVDD pin through the ferrite and the decoupling.

    The ferrite and the capacitors form a voltage divider:
        H(f) = Z_C / (Z_FB + Z_C)
    The ferrite is its DC resistance plus an inductance that turns resistive at
    high frequency (datasheet: |Z| at 100 MHz):
        Z_FB = R_dc + (sL || R_ac)
    Every capacitor has its ESR and ESL, and they are in parallel:
        1 / Z_C = sum 1 / (ESR + s ESL + 1 / (s C))

    Parameters
    ----------
    frequencies : np.ndarray
        Frequencies in Hz (> 0).
    ferrite_dcr_ohm, ferrite_l_h, ferrite_z100_ohm : float
        Ferrite DC resistance (ohm), low-frequency inductance (H) and |Z| at 100 MHz (ohm).
    capacitors : list of (C, ESR, ESL)
        Decoupling capacitors at the pin, F, ohm, H.

    Returns
    -------
    np.ndarray
        Complex H(f), AVDD ripple / +3V3 ripple.
    """

    z_fb = _ferrite_impedance(frequencies, ferrite_dcr_ohm, ferrite_l_h, ferrite_z100_ohm)
    z_c = _shunt_impedance(frequencies, capacitors)
    return z_c / (z_fb + z_c)


# Source: [DS] AD9744 Rev. C (PSRR AVDD / DVDD) + [ASSUMPTION] ripple level | Req: PWR-002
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
    """
    Feed the supply of the DAC board through to the DAC output.

    DC: the AVDD current drops a little voltage on the ferrite resistance, and
    AVDD must stay inside the AD9744 range 2.7 ... 3.6 V:
        V_AVDD = V_supply - I_AVDD * R_dc
    AC: a ripple on +3V3 (sine, amplitude ripple_v at ripple_hz) is divided down
    by the ferrite and the capacitors (supply_filter_response). The DAC passes
    the AVDD ripple to its output with the datasheet PSRR in % FSR per volt:
        e(t) = PSRR / 100 * FSR * |H(f_r)| * ripple_v * sin(2 pi f_r t),  FSR = 2 * full_scale
    Without a ripple value the signal is unchanged and only the DC check runs.

    Parameters
    ----------
    samples : np.ndarray
        DAC output in model units on the analog grid.
    full_scale : float
        DAC full scale (peak) in model units.
    sampling_rate : float
        Analog grid rate Fs_a, Hz.
    supply_v, load_a : float
        +3V3 voltage (V) and AVDD current (A).
    ripple_v, ripple_hz : float or None
        Ripple amplitude on +3V3 (V peak) and its frequency (Hz); None = no ripple.
    psrr_pct_fsr_per_v : float
        AVDD power-supply rejection, % FSR / V (datasheet).
    ferrite_dcr_ohm, ferrite_l_h, ferrite_z100_ohm, capacitors
        As in supply_filter_response.

    Returns
    -------
    dict
        "signal" (model units), "avdd_v" (DC, V), "avdd_ripple_v" (peak at the pin, V),
        "error_dbfs" (ripple tone at the output, dBFS; None without ripple).
    """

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
    return {"signal": samples + error, "avdd_v": avdd, "avdd_ripple_v": pin,
            "error_dbfs": float(20 * np.log10(amp / full_scale)) if amp > 0 else None}
