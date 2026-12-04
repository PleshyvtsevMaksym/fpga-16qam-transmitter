"""04-05 Coaxial cable: lossy transmission line between the back-termination and the load."""

import numpy as np
from scipy import fft as _fft

from validation import check_number, check_optional_number, check_signal

SPEED_OF_LIGHT = 299_792_458.0     # m/s


# Voltage transfer of a source, a lossy line and a load, per frequency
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


# Send the amplifier output through the back-termination and a coaxial cable to the load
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
