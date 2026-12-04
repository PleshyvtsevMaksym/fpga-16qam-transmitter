"""03 Physical DAC pipeline: quantization -> nonlinearity -> clock jitter -> ZOH -> noise -> pins."""

from importlib import import_module

import numpy as np

_dac = import_module("03_physical_dac")
quantize_dac = _dac.quantize_dac
compute_full_scale = _dac.compute_full_scale
apply_dac_nonlinearity = _dac.apply_dac_nonlinearity
add_clock_jitter = _dac.add_clock_jitter
apply_zero_order_hold = _dac.apply_zero_order_hold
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
    clock_jitter_rms: float | None,
    analog_oversampling: int,
    dac_nsd_dbfs_hz: float | None,
    dac_full_scale_current_a: float,
    dac_iv_transimpedance_ohm: float,
    seed: int | None
) -> dict:
    # 0. One seed per random effect (None = new random numbers every run)
    if seed is None:
        jitter_seed, noise_seed = None, None
    else:
        jitter_seed, noise_seed = seed, seed + 1

    # 1. DAC full scale set by the FPGA output scaling (back-off)
    if full_scale is None:
        full_scale = compute_full_scale(if_samples, dac_backoff_db)

    # 2. Static transfer curve: quantization and nonlinearity
    quantized = quantize_dac(if_samples, dac_bits, full_scale)
    signal = apply_dac_nonlinearity(
        quantized, full_scale, dac_hd2_dbc, dac_hd3_dbc, dac_hd_test_level_dbfs,
    )
    static = signal

    # 3. Clock jitter of the update instants
    signal = add_clock_jitter(signal, clock_jitter_rms, sampling_rate, jitter_seed)
    clocked = signal

    # 4. Zero-order hold on the analog grid
    analog_rate = analog_oversampling * sampling_rate
    held = apply_zero_order_hold(signal, analog_oversampling)

    # 5. DAC output noise floor over the analog bandwidth
    signal = add_dac_noise(held, dac_nsd_dbfs_hz, full_scale, analog_rate, noise_seed)

    # 6. Pin currents and the differential voltage across R2 / R3 (pure scaling,
    #    every impairment above is already in the signal)
    electrical = convert_dac_output(signal, full_scale, dac_full_scale_current_a, dac_iv_transimpedance_ohm)

    return {
        "full_scale": full_scale,
        "analog_sampling_rate": analog_rate,
        "quantized": quantized,     # 01, Fs
        "static": static,           # 02 transfer curve, Fs
        "clocked": clocked,         # 03 clock jitter, Fs
        "held": held,               # 04 ZOH, Fs_a
        "output": signal,           # 05 noise, Fs_a (model units)
        "electrical": electrical,   # 06 pin currents and voltage, Fs_a
    }
