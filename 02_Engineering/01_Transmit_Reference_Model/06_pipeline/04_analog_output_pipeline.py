"""04 Analog output pipeline: transformer T1 -> board LC filter -> 50 ohm load."""

from importlib import import_module

import numpy as np

_analog = import_module("04_analog_output")
apply_transformer = _analog.apply_transformer
apply_lc_ladder_filter = _analog.apply_lc_ladder_filter


# DAC pin voltage -> voltage on the load (what the instrument sees)
def run_analog_output_pipeline(
    electrical: dict,
    sampling_rate: float,
    transformer_turns_ratio: float | None,
    transformer_low_corner_hz: float | None,
    transformer_high_corner_hz: float | None,
    filter_lc: dict | None,
    output_impedance_ohm: float,
    load_impedance_ohm: float | None
) -> dict:

    # 1. Transformer T1: differential voltage across R2 / R3 -> single-ended (None = no transformer)
    samples = electrical["signal"]
    turns_ratio = 1.0
    if transformer_turns_ratio is not None:
        turns_ratio = transformer_turns_ratio
        samples = apply_transformer(samples, sampling_rate, transformer_turns_ratio,
                                    transformer_low_corner_hz, transformer_high_corner_hz)

    # 2. Board LC reconstruction filter, passband gain 1 (None = no filter)
    filtered = np.copy(samples)
    if filter_lc is not None:
        filtered = apply_lc_ladder_filter(samples, sampling_rate, **filter_lc)

    # 3. Load: the board source resistance and the load form a divider (None = high-Z load)
    divider = 1.0
    if load_impedance_ohm is not None:
        divider = load_impedance_ohm / (load_impedance_ohm + output_impedance_ohm)
    output = divider * filtered

    return {
        "transformed": samples,
        "filtered": filtered,
        "output": output,
        "full_scale": turns_ratio * divider * electrical["full_scale"],
        "load_impedance": load_impedance_ohm,
    }
