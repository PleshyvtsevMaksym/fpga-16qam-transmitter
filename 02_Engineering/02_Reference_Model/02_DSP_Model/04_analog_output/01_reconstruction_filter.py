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


# Source: [DESIGN] prototype low-pass (scipy butter / bessel / cheby1 / ellip) for design studies | Req: OUT-001..004, SYS-007 | Book: Johnson (reconstruction filter)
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


# ------------------------------------------------------------------ board LC ladder

LC_POSITIONS = ("C1", "L2", "Cp2", "C3", "L4", "Cp4", "C5")


# Source: [DESIGN] polynomial helper (own)
def _poly(*c):
    """Polynomial in s (highest power first)."""
    return np.atleast_1d(np.asarray(c, dtype=float))


# Source: [DS] 1008CS inductors (DCR, SRF), C0G capacitors + [SCH] C11..C15, L12, L14 | Req: OUT-001..004
def _elements(values, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0):
    """ABCD sections of the ladder as (numerator 2x2 polys, denominator poly), s normalised by w0."""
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


# Source: [DESIGN] ABCD ladder analysis | Req: OUT-001..004
def _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0):
    """Numerator and denominator of H(s/w0) = V_load / V_source * (R_S + R_L) / R_L."""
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


# Source: [SCH] board LC ladder (BOM variants) | Req: SYS-007, SYS-008, OUT-001..004
def lc_ladder_response(
    frequencies: np.ndarray,
    values: dict,
    source_ohm: float,
    load_ohm: float,
    inductor_dcr_ohm: dict | None,
    inductor_srf_hz: dict | None,
    capacitor_esl_h: float | None
) -> np.ndarray:
    """
    Complex response of the board LC ladder at the given frequencies.

    The filter sits between the source resistance R_S (2 x 24.9 ohm behind the
    1:1 transformer) and the load R_L (cable + instrument). Each part is an ABCD
    matrix and the chain is their product. A shunt capacitor is a parallel
    branch, a series inductor (with Cp across it) is a series branch:
        Y_C = sC / (1 + s^2 L_ESL C),   Z_L = (sL + r) / (1 + s Cp (sL + r))
    The inductor loss r is its datasheet DC resistance (1008CS DCR max), and
    its self capacitance C_self, parallel to Cp, follows from the datasheet SRF:
        C_self = 1 / ((2 pi SRF)^2 L)
    The load voltage of the whole ladder is
        V_L / V_S = R_L / (A R_L + B + R_S (C R_L + D))
    and it is scaled by (R_S + R_L) / R_L so the passband gain is 1; the
    resistive halving R_L / (R_S + R_L) stays in the 04-02 divider.

    Parameters
    ----------
    frequencies : np.ndarray
        Frequencies in Hz.
    values : dict
        Part values "C1", "L2", "Cp2", "C3", "L4", "Cp4", "C5" in F and H; Cp None = DNP.
    source_ohm, load_ohm : float
        Source and load resistance, ohm.
    inductor_dcr_ohm : dict or None
        DC resistance of "L2" and "L4" in ohm (datasheet); None = lossless.
    inductor_srf_hz : dict or None
        Self-resonant frequency of "L2" and "L4" in Hz (datasheet); None = no self capacitance.
    capacitor_esl_h : float or None
        Capacitor series inductance in H; None = ideal.

    Returns
    -------
    np.ndarray
        Complex H(f), 1 at DC for a lossless ladder.
    """

    w0 = 2 * np.pi * 10e6
    num, den = _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h, w0)
    s = 1j * 2 * np.pi * np.asarray(frequencies, float) / w0
    return np.polyval(num, s) / np.polyval(den, s)


# Source: [SCH] board LC ladder (BOM variants) | Req: SYS-007, SYS-008, OUT-001..004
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
    """
    Low-pass the DAC output with the real board LC ladder.

    Same job as apply_reconstruction_filter, but the response comes from the
    actual capacitor and inductor values of the board (lc_ladder_response)
    instead of an ideal prototype. The analog H(s) is made digital with the bilinear transform,
    pre-warped so the response is exact at prewarp_hz (default: Fs_DAC area
    images, 50 MHz):
        s -> s * f_w / ((Fs_a / pi) tan(pi f_w / Fs_a))
    Causal, so the delay is real. Input must be a voltage.

    Parameters
    ----------
    samples : np.ndarray
        DAC electrical output on the analog grid, V.
    unit : str
        Unit of samples; must be "V".
    sampling_rate : float
        Analog grid rate Fs_a in Hz.
    values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h
        As in lc_ladder_response.
    prewarp_hz : float or None
        Frequency where digital and analog responses match, Hz; None = 50 MHz.

    Returns
    -------
    np.ndarray
        Filtered voltage, V, same length.
    """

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
