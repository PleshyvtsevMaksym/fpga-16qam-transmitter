"""04-03 Analog noise: output amplifier noise on the load (datasheet e_n, i_n) and AWGN at a given SNR (theory)."""

import numpy as np

from validation import check_number, check_optional_number, check_signal

BOLTZMANN = 1.380649e-23           # J/K


# Add the white noise of the output amplifier to the voltage on the load
def add_analog_noise(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    voltage_noise_density: float | None,
    current_noise_density: float | None,
    source_resistance: float,
    noise_gain: float,
    temperature: float,
    seed: int | None
) -> dict:
    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Unit must be "V": analog noise is added to the load voltage.')

    # 1.2 Sampling rate and circuit values
    check_number("Sampling rate", sampling_rate, "positive")
    check_number("Source resistance", source_resistance, "non-negative")
    check_number("Noise gain", noise_gain, "non-negative")
    check_number("Temperature", temperature, "non-negative")

    # 1.3 Noise densities (None = off)
    check_optional_number("Voltage noise density", voltage_noise_density, "non-negative")
    check_optional_number("Current noise density", current_noise_density, "non-negative")
    if current_noise_density is not None and voltage_noise_density is None:
        raise ValueError("Current noise density needs the voltage noise density (amplifier present).")

    # 2. No amplifier noise -> clean copy
    if voltage_noise_density is None:
        return {"output": samples.astype(float), "noise_density": 0.0, "noise_rms": 0.0}

    # 3. Input-referred noise density: e_n, i_n * R_s and resistor thermal noise add as RMS
    i_n = 0.0 if current_noise_density is None else current_noise_density
    e_in = np.sqrt(voltage_noise_density ** 2 + (i_n * source_resistance) ** 2
                   + 4 * BOLTZMANN * temperature * source_resistance)

    # 4. Noise density on the load
    e_out = noise_gain * e_in

    # 5. RMS noise on the simulation grid (white over 0 ... Fs_a / 2)
    sigma = e_out * np.sqrt(sampling_rate / 2)

    # 6. Add the noise
    rng = np.random.default_rng(seed)
    output = samples + sigma * rng.standard_normal(samples.size)

    return {"output": output, "noise_density": float(e_out), "noise_rms": float(sigma)}


# Add white Gaussian noise at a given signal-to-noise ratio
def add_awgn(
    samples: np.ndarray,
    snr_db: float | None,
    seed: int | None
) -> np.ndarray:
    # 1. Input validation
    samples = np.asarray(samples)

    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D array.")

    # 2. No noise requested -> clean copy
    if snr_db is None:
        return samples.copy()

    # 3. Signal power
    p_signal = np.mean(np.abs(samples) ** 2)

    # 4. Noise power from SNR
    snr_linear = 10 ** (snr_db / 10)
    p_noise = p_signal / snr_linear

    # 5. Random generator (seed only makes results repeatable)
    rng = np.random.default_rng(seed)

    # 6. Generate noise
    if np.iscomplexobj(samples):
        sigma = np.sqrt(p_noise / 2)
        noise = sigma * (
            rng.standard_normal(samples.size)
            + 1j * rng.standard_normal(samples.size)
        )
    else:
        sigma = np.sqrt(p_noise)
        noise = sigma * rng.standard_normal(samples.size)

    # 7. Add noise
    return samples + noise
