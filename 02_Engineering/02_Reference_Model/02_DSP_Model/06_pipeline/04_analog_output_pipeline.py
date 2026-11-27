"""
04 Analog output pipeline: DAC electrical output -> voltage on the load.

    DAC electrical output (03-08, V)
      -> 01 reconstruction filter   type, order, cutoff, ripple, stopband
      -> 02 output stage            buffer, gain, rail clipping, Zout / Zload
      -> 03 analog noise            op-amp e_n, i_n, resistor thermal noise
      = transmitter output: voltage on the load (what the instruments see)
"""

from importlib import import_module

import numpy as np

_analog = import_module("04_analog_output")
apply_reconstruction_filter = _analog.apply_reconstruction_filter
apply_output_stage = _analog.apply_output_stage
add_analog_noise = _analog.add_analog_noise


def run_analog_output_pipeline(
    electrical: dict,
    sampling_rate: float,
    filter_type: str | None,
    filter_order: int,
    filter_cutoff_hz: float,
    filter_ripple_db: float | None,
    filter_stopband_db: float | None,
    buffer_enabled: bool,
    voltage_gain: float | None,
    voltage_min_v: float | None,
    voltage_max_v: float | None,
    output_impedance_ohm: float,
    load_impedance_ohm: float | None,
    opamp_voltage_noise_v_rthz: float | None,
    opamp_current_noise_a_rthz: float | None,
    source_resistance_ohm: float,
    temperature_k: float,
    noise_seed: int | None
) -> dict:
    """
    Pass the DAC pin signal through the filter (04-01), output stage (04-02)
    and add the amplifier noise (04-03).

    The result is the voltage on the load, what the 05 instruments measure.
    The amplifier noise reaches the load with its noise gain times the divider
    (non-inverting / buffer: max(1, G), inverting: 1 + |G|):
        noise_gain = noise_gain_amp * R_L / (R_L + R_out)
    Its 0 dBFS level is the DAC full scale times the stage gain:
        full_scale_load = |G * divider| * full_scale_DAC
    Filter type None skips the filter; a current input (A) stops with an error.

    Parameters
    ----------
    electrical : dict
        03-08 result: "signal", "unit", "full_scale", "dc_level".
    sampling_rate : float
        Sample rate of the signal in Hz (analog grid Fs_a).
    filter_type, filter_order, filter_cutoff_hz : str or None, int, float
        Reconstruction filter (04-01); type None = no filter.
    filter_ripple_db, filter_stopband_db : float or None
        Passband ripple (cheby1, ellip) and stopband attenuation (ellip), dB.
    buffer_enabled, voltage_gain : bool, float or None
        Output stage (04-02): unity buffer and op-amp gain (None = no amplifier).
    voltage_min_v, voltage_max_v : float or None
        Output swing of the active stage, V (None = no clipping).
    output_impedance_ohm, load_impedance_ohm : float, float or None
        Source resistance and load (None = high-Z), ohm.
    opamp_voltage_noise_v_rthz, opamp_current_noise_a_rthz : float or None
        Op-amp e_n (V/sqrt(Hz), None = no noise) and i_n (A/sqrt(Hz)), 04-03.
    source_resistance_ohm, temperature_k : float
        Resistance at the op-amp input, ohm, and its temperature, K.
    noise_seed : int or None
        Seed of the analog noise.

    Returns
    -------
    dict
        "filtered" (filter output, V), "source" (stage output before Zout, V),
        "output" (load voltage with noise, V), "load_clean" (without 04-03 noise, V),
        "unit" ("V"), "full_scale" (load peak at digital full scale, V), "dc_level" (V),
        "gain", "clipped_samples", "load_impedance", "noise_density" (V/sqrt(Hz) on
        the load), "noise_rms" (V).
    """

    # 1. Input validation
    if not isinstance(electrical, dict) or not {"signal", "unit", "full_scale", "dc_level"} <= set(electrical):
        raise ValueError("Electrical output must be the 03-08 result dict.")
    samples = electrical["signal"]
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.size == 0:
        raise ValueError("DAC output must be a non-empty 1D NumPy array.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    if electrical["unit"] != "V":
        raise ValueError("The analog output needs a voltage: the DAC output is a current (A); "
                         "set the 03-08 I/V conversion (transimpedance).")

    # 2. 04-01 Reconstruction filter (unity passband gain)
    filtered = samples.copy()
    if filter_type is not None:
        filtered = apply_reconstruction_filter(
            samples, "V", sampling_rate, filter_type, filter_order,
            filter_cutoff_hz, filter_ripple_db, filter_stopband_db,
        )

    # 3. 04-02 Output stage: gain, clipping, output / load divider
    stage = apply_output_stage(
        filtered, "V", buffer_enabled, voltage_gain, voltage_min_v, voltage_max_v,
        output_impedance_ohm, load_impedance_ohm,
    )

    # 4. 04-03 Amplifier noise on the load (only with an active stage)
    active = buffer_enabled or voltage_gain is not None
    gain_amp = 1.0 if voltage_gain is None else voltage_gain
    noise_gain_amp = 1 + abs(gain_amp) if gain_amp < 0 else max(1.0, gain_amp)
    noise = add_analog_noise(
        stage["output"], "V", sampling_rate,
        opamp_voltage_noise_v_rthz if active else None,
        opamp_current_noise_a_rthz if active else None,
        source_resistance_ohm, noise_gain_amp * stage["divider"], temperature_k, noise_seed,
    )

    return {
        "filtered": filtered,
        "source": stage["source"],
        "output": noise["output"],
        "load_clean": stage["output"],
        "unit": "V",
        "full_scale": abs(stage["gain"]) * electrical["full_scale"],
        "dc_level": stage["gain"] * electrical["dc_level"],
        "gain": stage["gain"],
        "clipped_samples": stage["clipped_samples"],
        "load_impedance": load_impedance_ohm,
        "noise_density": noise["noise_density"],
        "noise_rms": noise["noise_rms"],
    }
