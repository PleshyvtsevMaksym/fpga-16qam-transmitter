"""03 Physical DAC pipeline: quantization -> static errors -> clock -> ZOH, glitches, settling -> noise -> supply -> pins."""

from importlib import import_module

import numpy as np

_dac = import_module("03_physical_dac")
quantize_dac = _dac.quantize_dac
compute_full_scale = _dac.compute_full_scale
apply_dac_nonlinearity = _dac.apply_dac_nonlinearity
apply_offset_gain_error = _dac.apply_offset_gain_error
add_clock_jitter = _dac.add_clock_jitter
add_clock_phase_noise = _dac.add_clock_phase_noise
apply_zero_order_hold = _dac.apply_zero_order_hold
add_dac_glitches = _dac.add_dac_glitches
apply_settling = _dac.apply_settling
apply_supply_ripple = _dac.apply_supply_ripple
add_dac_noise = _dac.add_dac_noise
convert_dac_output = _dac.convert_dac_output


# Turn FPGA output samples into the output of a real DAC
def run_physical_dac_pipeline(
    if_samples: np.ndarray,
    sampling_rate: float,
    full_scale: float | None,
    dac_bits: int | None,
    dac_backoff_db: float,
    dac_hd2_dbc: float | None,
    dac_hd3_dbc: float | None,
    dac_hd_test_level_dbfs: float,
    dac_offset_error_pct_fsr: float | None,
    dac_gain_error_pct_fsr: float | None,
    clock_jitter_rms: float | None,
    dac_jitter_rms: float | None,
    clock_phase_noise_offsets_hz: list | None,
    clock_phase_noise_dbc_hz: list | None,
    analog_oversampling: int,
    dac_full_scale_voltage: float,
    dac_glitch_impulse_vs: float | None,
    dac_glitch_duration_s: float,
    dac_settling_time_s: float | None,
    dac_settling_accuracy: float,
    dac_nsd_dbfs_hz: float | None,
    dac_output_type: str,
    dac_output_full_scale_v: float | None,
    dac_output_midscale_v: float | None,
    dac_current_mode: str | None,
    dac_full_scale_current_a: float | None,
    dac_iv_transimpedance_ohm: float | None,
    dac_iv_bias_v: float | None,
    seed: int | None,
    dac_supply: dict | None
) -> dict:
    # 0. One seed per random effect (None = new random numbers every run)
    if seed is None:
        jitter_seed, noise_seed, phase_noise_seed = None, None, None
    else:
        jitter_seed, noise_seed, phase_noise_seed = seed, seed + 1, seed + 2

    # 1. DAC full scale set by the FPGA output scaling (back-off)
    if full_scale is None:
        full_scale = compute_full_scale(if_samples, dac_backoff_db)

    # 2. Static transfer curve: quantization, nonlinearity, offset/gain
    quantized = quantize_dac(if_samples, dac_bits, full_scale)
    signal = apply_dac_nonlinearity(
        quantized, full_scale, dac_hd2_dbc, dac_hd3_dbc, dac_hd_test_level_dbfs,
    )
    signal = apply_offset_gain_error(
        signal, full_scale, dac_offset_error_pct_fsr, dac_gain_error_pct_fsr,
    )
    static = signal

    # 3. Clock: white jitter and phase noise of the update instants
    signal = add_clock_jitter(
        signal, clock_jitter_rms, sampling_rate, dac_jitter_rms, jitter_seed,
    )
    signal = add_clock_phase_noise(
        signal, sampling_rate, clock_phase_noise_offsets_hz,
        clock_phase_noise_dbc_hz, phase_noise_seed,
    )
    clocked = signal

    # 4. Output dynamics on the analog grid: ZOH -> glitches -> settling
    analog_rate = analog_oversampling * sampling_rate
    held = apply_zero_order_hold(signal, analog_oversampling)

    # Glitches depend on the digital codes (bit toggles), not on the analog
    # level after nonlinearity/offset/gain: count them on the quantized codes
    held_codes = apply_zero_order_hold(quantized, analog_oversampling)
    glitches = add_dac_glitches(
        held_codes, analog_oversampling, analog_rate, full_scale, dac_bits,
        dac_glitch_impulse_vs, dac_glitch_duration_s, dac_full_scale_voltage,
    ) - held_codes
    signal = held + glitches
    glitched = signal
    signal = apply_settling(
        signal, analog_rate, dac_settling_time_s, dac_settling_accuracy,
    )

    # 5. DAC output noise floor over the analog bandwidth
    signal = add_dac_noise(
        signal, dac_nsd_dbfs_hz, full_scale, analog_rate, noise_seed,
    )

    # 6. Supply: AVDD DC check and the +3V3 ripple through ferrite, capacitors and PSRR
    supply = None
    if dac_supply is not None:
        supply = apply_supply_ripple(signal, full_scale, analog_rate, **dac_supply)
        signal = supply.pop("signal")

    # 7. Electrical output: volts or amperes at the DAC pins (pure scaling,
    #    every impairment above is already in the signal)
    electrical = convert_dac_output(
        signal, full_scale, dac_output_type, dac_output_full_scale_v, dac_output_midscale_v,
        dac_current_mode, dac_full_scale_current_a, dac_iv_transimpedance_ohm, dac_iv_bias_v,
    )

    return {
        "full_scale": full_scale,
        "analog_sampling_rate": analog_rate,
        "quantized": quantized,     # 01, Fs
        "static": static,           # 01-02 transfer curve, Fs
        "clocked": clocked,         # 03 clock, Fs
        "held": held,               # 04 ZOH, Fs_a
        "glitched": glitched,       # 04 glitches, Fs_a
        "output": signal,           # 04 settling + 05 noise + 07 supply, Fs_a (model units)
        "electrical": electrical,   # 06 V or A at the DAC pins, Fs_a
        "supply": supply,           # 07 AVDD DC / ripple
    }
