"""03 PCB chain pipeline: DAC (quantization -> nonlinearity -> jitter -> ZOH -> noise -> pins) -> T1 -> LC filter -> load."""

from importlib import import_module

import numpy as np

_pcb = import_module("03_pcb_chain")
quantize_dac = _pcb.quantize_dac
apply_dac_nonlinearity = _pcb.apply_dac_nonlinearity
add_clock_jitter = _pcb.add_clock_jitter
apply_zero_order_hold = _pcb.apply_zero_order_hold
add_dac_noise = _pcb.add_dac_noise
convert_dac_output = _pcb.convert_dac_output
apply_transformer = _pcb.apply_transformer
apply_lc_ladder_filter = _pcb.apply_lc_ladder_filter


# FPGA output samples -> voltage on the load of the DAC board
def run_pcb_chain_pipeline(
    if_samples: np.ndarray,
    sampling_rate: float,
    full_scale: float,
    dac_bits: int | None,
    dac_hd2_dbc: float | None,
    dac_hd3_dbc: float | None,
    dac_hd_test_level_dbfs: float,
    clock_jitter_rms: float | None,
    analog_oversampling: int,
    dac_nsd_dbfs_hz: float | None,
    dac_full_scale_current_a: float,
    dac_iv_transimpedance_ohm: float,
    seed: int | None,
    transformer_turns_ratio: float | None,
    transformer_low_corner_hz: float | None,
    transformer_high_corner_hz: float | None,
    filter_lc: dict | None,
    output_impedance_ohm: float,
    load_impedance_ohm: float | None
) -> dict:
    # 0. One seed per random effect (None = new random numbers every run)
    if seed is None:
        jitter_seed, noise_seed = None, None
    else:
        jitter_seed, noise_seed = seed, seed + 1

    # 1. Static transfer curve: quantization and nonlinearity
    quantized = quantize_dac(if_samples, dac_bits, full_scale)
    signal = apply_dac_nonlinearity(
        quantized, full_scale, dac_hd2_dbc, dac_hd3_dbc, dac_hd_test_level_dbfs,
    )
    static = signal

    # 2. Clock jitter of the update instants
    signal = add_clock_jitter(signal, clock_jitter_rms, sampling_rate, jitter_seed)
    clocked = signal

    # 3. Zero-order hold on the analog grid
    analog_rate = analog_oversampling * sampling_rate
    held = apply_zero_order_hold(signal, analog_oversampling)

    # 4. DAC output noise floor over the analog bandwidth
    signal = add_dac_noise(held, dac_nsd_dbfs_hz, full_scale, analog_rate, noise_seed)
    dac_output = signal

    # 5. Pin currents and the differential voltage across R2 / R3 (pure scaling,
    #    every impairment above is already in the signal)
    electrical = convert_dac_output(signal, full_scale, dac_full_scale_current_a, dac_iv_transimpedance_ohm)

    # 6. Transformer T1: differential voltage across R2 / R3 -> single-ended (None = no transformer)
    samples = electrical["signal"]
    turns_ratio = 1.0
    if transformer_turns_ratio is not None:
        turns_ratio = transformer_turns_ratio
        samples = apply_transformer(samples, analog_rate, transformer_turns_ratio,
                                    transformer_low_corner_hz, transformer_high_corner_hz)

    # 7. Board LC reconstruction filter, passband gain 1 (None = no filter)
    filtered = np.copy(samples)
    if filter_lc is not None:
        filtered = apply_lc_ladder_filter(samples, analog_rate, **filter_lc)

    # 8. Load: the board source resistance and the load form a divider (None = high-Z load)
    divider = 1.0
    if load_impedance_ohm is not None:
        divider = load_impedance_ohm / (load_impedance_ohm + output_impedance_ohm)
    output = divider * filtered

    return {
        "dac_full_scale": full_scale,
        "analog_sampling_rate": analog_rate,
        "quantized": quantized,       # 01, Fs
        "static": static,             # 02 transfer curve, Fs
        "clocked": clocked,           # 03 clock jitter, Fs
        "held": held,                 # 04 ZOH, Fs_a
        "dac_output": dac_output,     # 05 noise, Fs_a (model units)
        "electrical": electrical,     # 06 pin currents and voltage, Fs_a
        "transformed": samples,       # 07 T1, Fs_a
        "filtered": filtered,         # 08 LC filter, Fs_a
        "output": output,             # voltage on the load, Fs_a
        "full_scale": turns_ratio * divider * electrical["full_scale"],
        "load_impedance": load_impedance_ohm,
    }
