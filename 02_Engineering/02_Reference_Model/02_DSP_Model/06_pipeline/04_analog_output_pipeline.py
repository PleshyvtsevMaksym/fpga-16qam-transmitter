"""
04 Analog output pipeline: DAC electrical output -> voltage on the load.

    DAC electrical output (03-08, V, differential across R4 / R5)
      -> 06 transformer            SWB1010 1:1: gain, magnetising high-pass, leakage low-pass
      -> 01 reconstruction filter   type, order, cutoff, ripple, stopband (ideal prototype)
         or 07 LC ladder            the real board filter from its C / L values (filter_lc)
      -> 02 output stage            buffer, gain, rail clipping
      -> 04 amplifier limits        bandwidth, slew rate, output current (optional)
      -> 03 analog noise            op-amp e_n, i_n, resistor thermal noise (at the amplifier output)
      -> Zout + 05 coaxial cable    back-termination, lossy line, load (None length = divider only)
      = transmitter output: voltage on the load at the cable end (what the instruments see)

Reference planes: DAC_PINS (03-08 electrical), FILTER_OUTPUT ("filtered"),
AMPLIFIER_OUTPUT ("amplifier", source before Zout), CABLE_INPUT ("cable_input"),
CABLE_OUTPUT ("output" / "load_clean", the load).
"""

from importlib import import_module

import numpy as np

_analog = import_module("04_analog_output")
apply_reconstruction_filter = _analog.apply_reconstruction_filter
apply_output_stage = _analog.apply_output_stage
add_analog_noise = _analog.add_analog_noise
apply_amplifier_limits = _analog.apply_amplifier_limits
apply_coax_cable = _analog.apply_coax_cable
apply_lc_ladder_filter = _analog.apply_lc_ladder_filter
apply_transformer = _analog.apply_transformer


# Source: [SCH] DAC board output chain (04-01 ... 04-06) | Req: DSP-014, OUT-001 ... OUT-009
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
    noise_seed: int | None,
    amp_bandwidth_hz: float | None,
    amp_slew_rate_v_per_s: float | None,
    amp_current_limit_a: float | None,
    cable_length_m: float | None,
    cable_impedance_ohm: float,
    cable_velocity_factor: float,
    cable_loss_db_100m_sqrt_mhz: float,
    cable_loss_db_100m_per_mhz: float,
    filter_lc: dict | None,
    transformer_turns_ratio: float | None,
    transformer_insertion_loss_db: float | None,
    transformer_low_corner_hz: float | None,
    transformer_high_corner_hz: float | None
) -> dict:
    """
    Pass the DAC pin signal through the filter (04-01), output stage (04-02),
    amplifier limits (04-04), add the amplifier noise (04-03) at the amplifier
    output and drive the load through the back-termination and cable (04-05).

    The result is the voltage on the load, what the 05 instruments measure.
    The amplifier noise reaches the load with its noise gain times the divider
    (non-inverting / buffer: max(1, G), inverting: 1 + |G|):
        noise_gain = noise_gain_amp * R_L / (R_L + R_out)
    Its 0 dBFS level is the DAC full scale times the stage gain:
        full_scale_load = |G * divider| * full_scale_DAC
    Filter type None skips the filter; a current input (A) stops with an error.
    filter_lc (board LC ladder, 04-01) replaces the 04-01 prototype when given.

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
    amp_bandwidth_hz, amp_slew_rate_v_per_s, amp_current_limit_a : float or None
        Amplifier limits (04-04); None = off.
    cable_length_m : float or None
        Cable length, m; None = no cable (resistive divider R_L / (R_L + R_out)).
    cable_impedance_ohm, cable_velocity_factor : float
        Cable Z0 (ohm) and velocity factor.
    cable_loss_db_100m_sqrt_mhz, cable_loss_db_100m_per_mhz : float
        Cable loss coefficients, dB/100 m.
    filter_lc : dict or None
        Keyword arguments of 04-01 apply_lc_ladder_filter (values, source_ohm, load_ohm,
        inductor_dcr_ohm, inductor_srf_hz, capacitor_esl_h); None = use the 04-01 prototype.
    transformer_turns_ratio : float or None
        04-06 turns ratio N; None = no transformer.
    transformer_insertion_loss_db, transformer_low_corner_hz, transformer_high_corner_hz : float or None
        04-06 insertion loss (dB) and -3 dB corners (Hz); None = ideal.

    Returns
    -------
    dict
        "filtered" (filter output, V), "source" (stage output before Zout, V),
        "amplifier" (amplifier output before Zout, V), "cable_input" (V, = load without cable),
        "output" (load voltage with noise, V), "load_clean" (without 04-03 noise, V),
        "unit" ("V"), "full_scale" (load peak at digital full scale, V, cable loss not included),
        "amplifier_full_scale" (same at the amplifier output, V), "dc_level" (V),
        "gain", "clipped_samples", "load_impedance", "noise_density" (V/sqrt(Hz) on
        the load, cable loss not included), "noise_rms" (V), "slew_limited_samples",
        "current_limited_samples", "cable_delay_s" (0 without cable).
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

    # 2. 04-06 Transformer: differential voltage of R4 / R5 -> single-ended filter input
    tr_gain = 1.0
    dc_in = electrical["dc_level"]
    if transformer_turns_ratio is not None:
        tr = apply_transformer(samples, "V", sampling_rate, transformer_turns_ratio,
                               transformer_insertion_loss_db, transformer_low_corner_hz, transformer_high_corner_hz)
        samples, tr_gain = tr["output"], tr["gain"]
        dc_in = 0.0 if transformer_low_corner_hz is not None else tr_gain * dc_in

    # 3. Reconstruction filter (unity passband gain): board LC ladder or prototype (04-01)
    filtered = samples.copy()
    if filter_lc is not None:
        filtered = apply_lc_ladder_filter(samples, "V", sampling_rate, **filter_lc)
    elif filter_type is not None:
        filtered = apply_reconstruction_filter(
            samples, "V", sampling_rate, filter_type, filter_order,
            filter_cutoff_hz, filter_ripple_db, filter_stopband_db,
        )

    # 4. 04-02 Output stage: gain, clipping, output / load divider
    stage = apply_output_stage(
        filtered, "V", buffer_enabled, voltage_gain, voltage_min_v, voltage_max_v,
        output_impedance_ohm, load_impedance_ohm,
    )

    # 5. 04-04 Amplifier limits on the amplifier output (all None = unchanged)
    load_resistance = None if load_impedance_ohm is None else output_impedance_ohm + load_impedance_ohm
    limits = apply_amplifier_limits(
        stage["source"], "V", sampling_rate, amp_bandwidth_hz, amp_slew_rate_v_per_s,
        amp_current_limit_a, load_resistance,
    )
    amplifier = limits["output"]

    # 6. 04-03 Amplifier noise at the amplifier output (only with an active stage);
    #    it reaches the load through the same divider / cable as the signal
    active = buffer_enabled or voltage_gain is not None
    gain_amp = 1.0 if voltage_gain is None else voltage_gain
    noise_gain_amp = 1 + abs(gain_amp) if gain_amp < 0 else max(1.0, gain_amp)
    noise = add_analog_noise(
        np.zeros_like(amplifier), "V", sampling_rate,
        opamp_voltage_noise_v_rthz if active else None,
        opamp_current_noise_a_rthz if active else None,
        source_resistance_ohm, noise_gain_amp, temperature_k, noise_seed,
    )
    amp_noise = noise["output"]

    # 7. Back-termination and load: resistive divider, or 04-05 coaxial cable
    if cable_length_m is None:
        load_clean = stage["divider"] * amplifier
        load_noise = stage["divider"] * amp_noise
        cable_input = load_clean
        delay = 0.0
    else:
        line = (cable_length_m, cable_impedance_ohm, cable_velocity_factor,
                cable_loss_db_100m_sqrt_mhz, cable_loss_db_100m_per_mhz,
                output_impedance_ohm, load_impedance_ohm)
        cable = apply_coax_cable(amplifier, "V", sampling_rate, *line)
        load_clean, cable_input, delay = cable["output"], cable["input"], cable["delay_s"]
        load_noise = (apply_coax_cable(amp_noise, "V", sampling_rate, *line)["output"]
                      if np.any(amp_noise) else np.zeros_like(amp_noise))

    return {
        "filtered": filtered,
        "source": stage["source"],
        "amplifier": amplifier,
        "cable_input": cable_input,
        "output": load_clean + load_noise,
        "load_clean": load_clean,
        "unit": "V",
        "full_scale": abs(stage["gain"] * tr_gain) * electrical["full_scale"],
        "amplifier_full_scale": abs(gain_amp * tr_gain) * electrical["full_scale"],
        "dc_level": stage["gain"] * dc_in,
        "gain": stage["gain"],
        "clipped_samples": stage["clipped_samples"],
        "load_impedance": load_impedance_ohm,
        "noise_density": noise["noise_density"] * stage["divider"],
        "noise_rms": noise["noise_rms"] * stage["divider"],
        "slew_limited_samples": limits["slew_limited_samples"],
        "current_limited_samples": limits["current_limited_samples"],
        "cable_delay_s": delay,
    }
