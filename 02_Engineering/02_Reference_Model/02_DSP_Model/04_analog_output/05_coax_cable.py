"""04-05 Coaxial cable: lossy transmission line between the back-termination and the load."""

import numpy as np
from scipy import fft as _fft

from validation import check_number, check_optional_number, check_signal

SPEED_OF_LIGHT = 299_792_458.0     # m/s


# Source: [DS] RG-58 (Z0, velocity factor) + [ASSUMPTION] loss fit | Req: OUT-006, OUT-009
def cable_response(
    frequencies: np.ndarray,
    length_m: float,
    characteristic_impedance: float,
    velocity_factor: float,
    loss_db_100m_sqrt_mhz: float,
    loss_db_100m_per_mhz: float,
    source_impedance: float,
    load_impedance: float | None
) -> dict:
    """
    Voltage transfer of a source, a lossy line and a load, per frequency.

    The line has a propagation constant from its loss and its delay. The loss
    grows with sqrt(f) (conductor, skin effect) and with f (dielectric):
        alpha(f) = (a * sqrt(f_MHz) + b * f_MHz) / 100 * ln(10) / 20     (Np/m)
        beta(f) = 2 pi f / (v * c)                                       (rad/m)
    One line section is the ABCD matrix with gamma = alpha + j beta:
        A = D = cosh(gamma l),  B = Z0 sinh(gamma l),  C = sinh(gamma l) / Z0
    The source v_s behind Z_s drives the line, the load Z_L ends it:
        v_L / v_s = 1 / (A + B / Z_L + Z_s (C + D / Z_L))
        v_in / v_s = (A + B / Z_L) * v_L / v_s
    An open load (Z_L None) gives v_L / v_s = 1 / (A + Z_s C). Mismatch
    (Z_s or Z_L different from Z0) appears as reflections, not as a gain.

    Parameters
    ----------
    frequencies : np.ndarray
        Frequencies, Hz (>= 0).
    length_m : float
        Cable length, m.
    characteristic_impedance : float
        Z0, ohm.
    velocity_factor : float
        v = velocity / c, 0 < v <= 1.
    loss_db_100m_sqrt_mhz, loss_db_100m_per_mhz : float
        Loss coefficients a and b, dB/100 m (datasheet fit).
    source_impedance : float
        Z_s, ohm (back-termination).
    load_impedance : float or None
        Z_L, ohm; None = open.

    Returns
    -------
    dict
        "load" (v_L / v_s), "input" (v_in / v_s), "loss_db" (line loss, dB),
        "delay_s" (l / (v c)), "gamma_source", "gamma_load" (reflection coefficients).
    """

    f_mhz = np.asarray(frequencies, dtype=float) / 1e6
    alpha = (loss_db_100m_sqrt_mhz * np.sqrt(f_mhz) + loss_db_100m_per_mhz * f_mhz) / 100 * np.log(10) / 20
    beta = 2 * np.pi * f_mhz * 1e6 / (velocity_factor * SPEED_OF_LIGHT)
    gl = (alpha + 1j * beta) * length_m
    a_ = np.cosh(gl)
    b_ = characteristic_impedance * np.sinh(gl)
    c_ = np.sinh(gl) / characteristic_impedance
    if load_impedance is None:
        to_load = 1 / (a_ + source_impedance * c_)
        to_input = a_ * to_load
    else:
        to_load = 1 / (a_ + b_ / load_impedance + source_impedance * (c_ + a_ / load_impedance))
        to_input = (a_ + b_ / load_impedance) * to_load
    z0 = characteristic_impedance
    return {
        "load": to_load,
        "input": to_input,
        "loss_db": 20 * alpha * length_m / np.log(10),
        "delay_s": length_m / (velocity_factor * SPEED_OF_LIGHT),
        "gamma_source": (source_impedance - z0) / (source_impedance + z0),
        "gamma_load": 1.0 if load_impedance is None else (load_impedance - z0) / (load_impedance + z0),
    }


# Source: [DS] RG-58 / MH BNCL1.0MRG58 | Req: OUT-005, OUT-006, OUT-009
def apply_coax_cable(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    length_m: float,
    characteristic_impedance: float,
    velocity_factor: float,
    loss_db_100m_sqrt_mhz: float,
    loss_db_100m_per_mhz: float,
    source_impedance: float,
    load_impedance: float | None
) -> dict:
    """
    Send the amplifier output through the back-termination and a coaxial cable to the load.

    The amplifier is a voltage source v_s behind its output resistance Z_s.
    The cable is a lossy transmission line, so the voltage on the load is the
    source filtered by the line transfer of cable_response (loss, delay,
    reflections between Z_s, Z0 and Z_L):
        V_L(f) = H_L(f) * V_s(f),   V_in(f) = H_in(f) * V_s(f)
    Matched (Z_s = Z0 = Z_L) this is the usual half voltage with the cable
    loss and delay: H_L = 1/2 * exp(-gamma l). The transfer is applied with
    one FFT; the record is zero-padded so the delay and the reflections do not
    wrap around.

    Parameters
    ----------
    samples : np.ndarray
        Amplifier source voltage v_s (before Z_s), V.
    unit : str
        Must be "V".
    sampling_rate : float
        Analog grid rate Fs_a, Hz.
    length_m : float
        Cable length, m (> 0).
    characteristic_impedance : float
        Z0, ohm.
    velocity_factor : float
        Velocity factor, 0 < v <= 1.
    loss_db_100m_sqrt_mhz, loss_db_100m_per_mhz : float
        Loss coefficients, dB/100 m per sqrt(MHz) and per MHz.
    source_impedance : float
        Back-termination Z_s, ohm.
    load_impedance : float or None
        Load Z_L, ohm; None = open (high-Z scope).

    Returns
    -------
    dict
        "output" (load voltage, V), "input" (voltage at the cable input, V),
        "delay_s" (s), "gamma_source", "gamma_load".
    """

    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Cable input must be a voltage (unit "V").')

    # 1.2 Line
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Cable length", length_m, "positive")
    check_number("Characteristic impedance", characteristic_impedance, "positive")
    check_number("Velocity factor", velocity_factor, "positive")
    if velocity_factor > 1:
        raise ValueError("Velocity factor must be at most 1.")
    check_number("Loss per sqrt(MHz)", loss_db_100m_sqrt_mhz, "non-negative")
    check_number("Loss per MHz", loss_db_100m_per_mhz, "non-negative")

    # 1.3 Terminations
    check_number("Source impedance", source_impedance, "non-negative")
    check_optional_number("Load impedance", load_impedance, "positive")

    # 2. Zero padding: delay plus a few round trips of the reflections
    delay = length_m / (velocity_factor * SPEED_OF_LIGHT)
    guard = int(np.ceil(10 * delay * sampling_rate)) + 256
    n_fft = _fft.next_fast_len(samples.size + guard, real=True)

    # 3. Line transfer applied in the frequency domain
    f = np.fft.rfftfreq(n_fft, 1 / sampling_rate)
    resp = cable_response(f, length_m, characteristic_impedance, velocity_factor, loss_db_100m_sqrt_mhz,
                          loss_db_100m_per_mhz, source_impedance, load_impedance)
    spectrum = _fft.rfft(samples, n_fft)
    output = _fft.irfft(spectrum * resp["load"], n_fft)[:samples.size]
    cable_input = _fft.irfft(spectrum * resp["input"], n_fft)[:samples.size]

    return {
        "output": output,
        "input": cable_input,
        "delay_s": float(delay),
        "gamma_source": float(resp["gamma_source"]),
        "gamma_load": float(resp["gamma_load"]),
    }
