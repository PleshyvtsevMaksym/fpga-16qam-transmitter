"""04-03 Analog noise: output amplifier noise on the load (datasheet e_n, i_n) and AWGN at a given SNR (theory)."""

import numpy as np

BOLTZMANN = 1.380649e-23           # J/K


def _check_number(name, value, allow_zero):
    """Raise if value is not a finite real number >= 0 (or > 0)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be numeric.")
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'} and finite.")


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
    """
    Add the white noise of the output amplifier to the voltage on the load.

    Op-amp voltage noise, its current noise through the source resistance and
    the thermal noise of that resistance add as RMS at the amplifier input:
        e_in = sqrt(e_n^2 + (i_n * R_s)^2 + 4 k T R_s)
    The noise reaches the load with the gain from amplifier input to load:
        e_out = noise_gain * e_in                       (V/sqrt(Hz))
    On the simulation grid white noise fills 0 ... Fs_a / 2, so:
        sigma = e_out * sqrt(Fs_a / 2)

    Parameters
    ----------
    samples : np.ndarray
        Voltage on the load (04-02 output), V.
    unit : str
        Unit of samples; must be "V".
    sampling_rate : float
        Analog grid rate Fs_a, Hz.
    voltage_noise_density : float or None
        Op-amp e_n, V/sqrt(Hz); None = no amplifier noise (output = input).
    current_noise_density : float or None
        Op-amp i_n, A/sqrt(Hz); None = ignored.
    source_resistance : float
        Resistance seen by the op-amp input, ohm.
    noise_gain : float
        Gain from amplifier input to the load, V/V (stage noise gain * output divider).
    temperature : float
        Resistor temperature, K (290 = standard).
    seed : int or None
        Random seed; None = new noise every run.

    Returns
    -------
    dict
        "output" (load voltage with noise, V), "noise_density" (e_out, V/sqrt(Hz)),
        "noise_rms" (sigma, V).
    """

    # 1. Input validation

    # 1.1 Samples and unit
    if not isinstance(samples, np.ndarray):
        raise TypeError("Samples must be a NumPy array.")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D array.")
    if not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples):
        raise TypeError("Samples must contain real numeric values.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Samples must contain finite values.")
    if unit != "V":
        raise ValueError('Unit must be "V": analog noise is added to the load voltage.')

    # 1.2 Sampling rate and circuit values
    _check_number("Sampling rate", sampling_rate, allow_zero=False)
    _check_number("Source resistance", source_resistance, allow_zero=True)
    _check_number("Noise gain", noise_gain, allow_zero=True)
    _check_number("Temperature", temperature, allow_zero=True)

    # 1.3 Noise densities (None = off)
    if voltage_noise_density is not None:
        _check_number("Voltage noise density", voltage_noise_density, allow_zero=True)
    if current_noise_density is not None:
        _check_number("Current noise density", current_noise_density, allow_zero=True)
        if voltage_noise_density is None:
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


def add_awgn(
    samples: np.ndarray,
    snr_db: float | None,
    seed: int | None
) -> np.ndarray:
    """
    Add white Gaussian noise at a given signal-to-noise ratio.

    The noise power follows from the measured signal power:
        P_signal = mean(|x|^2)
        P_noise  = P_signal / 10^(SNR_dB / 10)
    Complex samples split it equally between I and Q:
        sigma = sqrt(P_noise / 2) (complex),   sqrt(P_noise) (real)

    Parameters
    ----------
    samples : np.ndarray
        Real or complex 1D samples taken from any DSP stage.
    snr_db : float or None
        Signal-to-noise ratio per sample in dB. None returns a clean copy.
    seed : int or None
        Seed for the random number generator, makes results repeatable.

    Returns
    -------
    np.ndarray
        Samples with added noise, same length and type as the input.
    """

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
