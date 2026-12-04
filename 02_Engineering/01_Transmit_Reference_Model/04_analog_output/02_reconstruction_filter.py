"""04-02 Reconstruction filter: the 5th-order LC ladder on the board, C1 - L2 // Cp2 - C3 - L4 // Cp4 - C5."""

import numpy as np
from scipy import signal

from validation import check_number, check_optional_number, check_signal

LC_POSITIONS = ("C1", "L2", "Cp2", "C3", "L4", "Cp4", "C5")

# Frequency scale for the polynomials (keeps the numbers near 1), rad/s
W0 = 2 * np.pi * 10e6


# Product of two 2x2 matrices whose entries are polynomials in s
def _multiply(m1, m2):
    product = [[None, None], [None, None]]
    for row in range(2):
        for col in range(2):
            product[row][col] = np.polyadd(np.polymul(m1[row][0], m2[0][col]),
                                           np.polymul(m1[row][1], m2[1][col]))
    return product


# ABCD matrix of a shunt capacitor with ESL: Y = sC / (1 + s^2 L_esl C)
def _shunt_capacitor(c, esl):
    y_num = [c * W0, 0.0]
    y_den = [esl * W0 * c * W0, 0.0, 1.0]
    matrix = [[y_den, [0.0]], [y_num, y_den]]
    return matrix, y_den


# ABCD matrix of a series inductor (DCR r) in parallel with Cp: Z = (sL + r) / (1 + s Cp (sL + r))
def _series_inductor(l, r, cp):
    z_num = [l * W0, r]
    z_den = [cp * W0 * l * W0, cp * W0 * r, 1.0]
    matrix = [[z_den, z_num], [[0.0], z_den]]
    return matrix, z_den


# Transfer function H(s / W0) of the loaded ladder, scaled to 1 in the passband
def _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h):

    # 1. Parasitics (None = ideal part)
    esl = capacitor_esl_h or 0.0
    sections = []
    for k in ("2", "4"):
        l = values["L" + k]
        r = 0.0 if inductor_dcr_ohm is None else inductor_dcr_ohm["L" + k]
        # Self capacitance from the datasheet SRF: C_self = 1 / ((2 pi SRF)^2 L)
        c_self = 0.0 if inductor_srf_hz is None else 1 / ((2 * np.pi * inductor_srf_hz["L" + k]) ** 2 * l)
        cp = (values["Cp" + k] or 0.0) + c_self
        sections.append(_series_inductor(l, r, cp))

    # 2. Chain C1, L2, C3, L4, C5 in order
    chain = [_shunt_capacitor(values["C1"], esl), sections[0],
             _shunt_capacitor(values["C3"], esl), sections[1],
             _shunt_capacitor(values["C5"], esl)]
    abcd = [[[1.0], [0.0]], [[0.0], [1.0]]]
    common_den = [1.0]
    for matrix, den in chain:
        abcd = _multiply(abcd, matrix)
        common_den = np.polymul(common_den, den)

    # 3. With source and load: V_load / V_source = R_L / (A R_L + B + C R_S R_L + D R_S),
    #    times (R_S + R_L) / R_L so the passband gain is 1 (the divider is applied later)
    a, b, c, d = abcd[0][0], abcd[0][1], abcd[1][0], abcd[1][1]
    rs, rl = source_ohm, load_ohm
    bottom = np.polyadd(np.polyadd(a * rl, b), np.polyadd(c * rs * rl, d * rs))
    top = common_den * (rs + rl)
    return np.trim_zeros(top, "f"), np.trim_zeros(bottom, "f")


# Complex response of the board filter at the given frequencies
def lc_ladder_response(
    frequencies: np.ndarray,
    values: dict,
    source_ohm: float,
    load_ohm: float,
    inductor_dcr_ohm: dict | None,
    inductor_srf_hz: dict | None,
    capacitor_esl_h: float | None
) -> np.ndarray:
    num, den = _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h)
    s = 1j * 2 * np.pi * np.asarray(frequencies, dtype=float) / W0
    return np.polyval(num, s) / np.polyval(den, s)


# Filter the DAC output with the board LC ladder (bilinear transform, exact at prewarp_hz)
def apply_lc_ladder_filter(
    samples: np.ndarray,
    sampling_rate: float,
    values: dict,
    source_ohm: float,
    load_ohm: float,
    inductor_dcr_ohm: dict | None,
    inductor_srf_hz: dict | None,
    capacitor_esl_h: float | None,
    prewarp_hz: float = 50e6
) -> np.ndarray:

    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=True)
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Source resistance", source_ohm, "positive")
    check_number("Load resistance", load_ohm, "positive")
    if not isinstance(values, dict) or set(values) != set(LC_POSITIONS):
        raise ValueError(f"Values must be a dict with keys {LC_POSITIONS}.")
    for name in ("C1", "L2", "C3", "L4", "C5"):
        check_number(name, values[name], "positive")
    check_optional_number("Cp2", values["Cp2"], "positive")
    check_optional_number("Cp4", values["Cp4"], "positive")
    for name, data in (("Inductor DCR", inductor_dcr_ohm), ("Inductor SRF", inductor_srf_hz)):
        if data is not None and (not isinstance(data, dict) or set(data) != {"L2", "L4"}):
            raise ValueError(f"{name} must be a dict with keys L2 and L4.")
    check_optional_number("Capacitor ESL", capacitor_esl_h, "positive")
    if not 0 < prewarp_hz < sampling_rate / 2:
        raise ValueError("Pre-warp frequency must be below the Nyquist frequency.")

    # 2. Analog zeros, poles and gain in real s (undo the W0 scaling, pre-warp the frequency axis)
    num, den = _transfer(values, source_ohm, load_ohm, inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h)
    zeros, poles, gain = signal.tf2zpk(num, den)
    warp = prewarp_hz / (sampling_rate / np.pi * np.tan(np.pi * prewarp_hz / sampling_rate))
    scale = W0 / warp
    zeros = zeros * scale
    poles = poles * scale
    gain = gain * scale ** (len(poles) - len(zeros))

    # 3. Bilinear transform and causal filtering
    zeros_d, poles_d, gain_d = signal.bilinear_zpk(zeros, poles, gain, fs=sampling_rate)
    sos = signal.zpk2sos(zeros_d, poles_d, gain_d)
    return signal.sosfilt(sos, samples)
