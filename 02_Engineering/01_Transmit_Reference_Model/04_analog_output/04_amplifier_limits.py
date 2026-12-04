"""04-04 Amplifier limits: finite bandwidth, slew rate and output current of the output op-amp (optional)."""

import numpy as np
from scipy import signal

from validation import check_number, check_optional_number, check_signal


# Apply the dynamic limits of a real op-amp to its output voltage
def apply_amplifier_limits(
    samples: np.ndarray,
    unit: str,
    sampling_rate: float,
    bandwidth_hz: float | None,
    slew_rate_v_per_s: float | None,
    current_limit_a: float | None,
    load_resistance: float | None
) -> dict:
    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Amplifier limits work on a voltage (unit "V").')

    # 1.2 Rates and limits
    check_number("Sampling rate", sampling_rate, "positive")
    check_optional_number("Bandwidth", bandwidth_hz, "positive")
    if bandwidth_hz is not None and bandwidth_hz >= sampling_rate / 2:
        raise ValueError("Amplifier bandwidth must be below Fs_a / 2 of the simulation grid.")
    check_optional_number("Slew rate", slew_rate_v_per_s, "positive")
    check_optional_number("Current limit", current_limit_a, "positive")
    check_optional_number("Load resistance", load_resistance, "positive")

    # 2. Closed-loop bandwidth: one pole (bilinear, causal)
    output = np.asarray(samples, dtype=float).copy()
    if bandwidth_hz is not None:
        sos = signal.butter(1, bandwidth_hz, btype="lowpass", fs=sampling_rate, output="sos")
        output = signal.sosfilt(sos, output)

    # 3. Slew rate: the step between two samples is limited
    slewed = 0
    if slew_rate_v_per_s is not None:
        max_step = slew_rate_v_per_s / sampling_rate
        if np.any(np.abs(np.diff(output)) > max_step):
            limited = np.empty_like(output)
            limited[0] = output[0]
            for n in range(1, output.size):
                step = output[n] - limited[n - 1]
                if step > max_step:
                    step = max_step
                    slewed += 1
                elif step < -max_step:
                    step = -max_step
                    slewed += 1
                limited[n] = limited[n - 1] + step
            output = limited

    # 4. Output current: voltage clipped at I_max * R_load
    current_limited = 0
    if current_limit_a is not None and load_resistance is not None:
        v_max = current_limit_a * load_resistance
        current_limited = int(np.count_nonzero(np.abs(output) > v_max))
        output = np.clip(output, -v_max, v_max)

    return {
        "output": output,
        "slew_limited_samples": int(slewed),
        "current_limited_samples": current_limited,
    }
