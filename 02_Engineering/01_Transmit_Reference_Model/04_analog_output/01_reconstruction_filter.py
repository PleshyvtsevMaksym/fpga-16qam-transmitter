"""
04-01 Reconstruction filter: analog low-pass after the DAC.

    apply_lc_ladder_filter    the real board filter: 5th-order LC ladder C1 - L2//Cp2 - C3 - L4//Cp4 - C5
                              (C11..C15, L12, L14), part values per variant (Butterworth, Chebyshev,
                              elliptic, Bessel), parasitics and source / load resistance
    lc_ladder_response        its analog frequency response (ABCD)
    apply_reconstruction_filter  ideal prototype (butter, bessel, cheby1, ellip) for the design studies
"""

import numpy as np
from scipy import signal

from validation import check_integer, check_number, check_optional_number, check_signal

FILTER_TYPES = ("butter", "bessel", "cheby1", "ellip")


# Low-pass the DAC output like the reconstruction filter on the board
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


# ------------------------------------------------------------------ board LC ladder

LC_POSITIONS = ("C1", "L2", "Cp2", "C3", "L4", "Cp4", "C5")


# Polynomial in s (highest power first)
def _poly(*c):
    return np.atleast_1d(np.asarray(c, dtype=float))


# ABCD sections of the ladder as (numerator 2x2 polys, denominator poly), s normalised by w0
def _elements(values, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0):
    sections = []
    for name in ("C1", "S2", "C3", "S4", "C5"):
        if name.startswith("C"):
            c = values[name] * w0
            esl = 0.0 if capacitor_esl_h is None else capacitor_esl_h * w0
            # Shunt capacitor with ESL: Y = sC / (1 + s^2 L_esl C)
            yn, yd = _poly(c, 0.0), _poly(esl * c, 0.0, 1.0)
            sections.append(([[yd, _poly(0.0)], [yn, yd]], yd))
        else:
            k = name[1]
            l_h = values[f"L{k}"]
            l = l_h * w0
            # Self capacitance from the datasheet SRF: C_self = 1 / ((2 pi SRF)^2 L)
            c_self = 0.0 if inductor_srf_hz is None else 1 / ((2 * np.pi * inductor_srf_hz[f"L{k}"]) ** 2 * l_h)
            cp = ((values[f"Cp{k}"] or 0.0) + c_self) * w0
            r = 0.0 if inductor_dcr_ohm is None else inductor_dcr_ohm[f"L{k}"]
            # Series inductor (ESR r) in parallel with Cp: Z = (sL + r) / (1 + s Cp (sL + r))
            zn, zd = _poly(l, r), _poly(cp * l, cp * r, 1.0)
            sections.append(([[zd, zn], [_poly(0.0), zd]], zd))
    return sections


# Numerator and denominator of H(s/w0) = V_load / V_source * (R_S + R_L) / R_L
def _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0):
    m = [[_poly(1.0), _poly(0.0)], [_poly(0.0), _poly(1.0)]]
    den = _poly(1.0)
    for sec, d in _elements(values, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0):
        m = [[np.polyadd(np.polymul(m[i][0], sec[0][j]), np.polymul(m[i][1], sec[1][j])) for j in range(2)]
             for i in range(2)]
        den = np.polymul(den, d)
    a, b, c, d = m[0][0], m[0][1], m[1][0], m[1][1]
    rs, rl = source_ohm, load_ohm
    bottom = np.polyadd(np.polyadd(a * rl, b), np.polyadd(c * rs * rl, d * rs))
    return np.trim_zeros(den * (rs + rl), "f"), np.trim_zeros(bottom, "f")


# Complex response of the board LC ladder at the given frequencies
def lc_ladder_response(
    frequencies: np.ndarray,
    values: dict,
    source_ohm: float,
    load_ohm: float,
    inductor_dcr_ohm: dict | None,
    inductor_srf_hz: dict | None,
    capacitor_esl_h: float | None
) -> np.ndarray:
    w0 = 2 * np.pi * 10e6
    num, den = _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0)
    s = 1j * 2 * np.pi * np.asarray(frequencies, float) / w0
    return np.polyval(num, s) / np.polyval(den, s)


# Low-pass the DAC output with the real board LC ladder
def apply_lc_ladder_filter(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    values: dict,
    source_ohm: float,
    load_ohm: float,
    inductor_dcr_ohm: dict | None,
    inductor_srf_hz: dict | None,
    capacitor_esl_h: float | None,
    prewarp_hz: float | None = None
) -> np.ndarray:
    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('LC ladder input must be a voltage (unit "V").')

    # 1.2 Rates and resistances
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Source resistance", source_ohm, "positive")
    check_number("Load resistance", load_ohm, "positive")

    # 1.3 Part values
    if not isinstance(values, dict) or set(values) != set(LC_POSITIONS):
        raise ValueError(f"Values must be a dict with keys {LC_POSITIONS}.")
    for name in ("C1", "L2", "C3", "L4", "C5"):
        check_number(name, values[name], "positive")
    for name in ("Cp2", "Cp4"):
        check_optional_number(name, values[name], "positive")

    # 1.4 Parasitics
    for name, data, rng in (("Inductor DCR", inductor_dcr_ohm, "non-negative"), ("Inductor SRF", inductor_srf_hz, "positive")):
        if data is not None:
            if not isinstance(data, dict) or set(data) != {"L2", "L4"}:
                raise ValueError(f"{name} must be a dict with keys L2 and L4.")
            for key, value in data.items():
                check_number(f"{name} {key}", value, rng)
    check_optional_number("Capacitor ESL", capacitor_esl_h, "positive")
    fw = 50e6 if prewarp_hz is None else prewarp_hz
    if not 0 < fw < sampling_rate / 2:
        raise ValueError("Pre-warp frequency must be below the Nyquist frequency.")

    # 2. Analog H(s): zeros, poles and gain in s (normalised polynomials scaled back by w0)
    w0 = 2 * np.pi * 10e6
    num, den = _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0)
    z, p, k = signal.tf2zpk(num, den)
    alpha = fw / (sampling_rate / np.pi * np.tan(np.pi * fw / sampling_rate))
    z, p = z * w0 / alpha, p * w0 / alpha
    k = k * (w0 / alpha) ** (len(p) - len(z))

    # 3. Bilinear transform and causal filtering
    zd, pd, kd = signal.bilinear_zpk(z, p, k, fs=sampling_rate)
    sos = signal.zpk2sos(zd, pd, kd)
    return signal.sosfilt(sos, samples)
