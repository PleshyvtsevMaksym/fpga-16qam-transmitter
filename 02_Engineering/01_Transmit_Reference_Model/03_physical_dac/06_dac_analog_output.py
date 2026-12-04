"""03-06 DAC analog output: model signal -> physical volts or amperes at the DAC pins."""

import numpy as np

from validation import check_number, check_signal

OUTPUT_TYPES = ("voltage", "current")
CURRENT_MODES = ("bipolar", "unipolar", "differential")


# Convert the DAC output from model units to the real signal at the DAC pins
def convert_dac_output(
    samples: np.ndarray,
    full_scale: float,
    output_type: str,
    full_scale_voltage: float | None,
    voltage_midscale: float | None,
    current_mode: str | None,
    full_scale_current: float | None,
    transimpedance: float | None,
    iv_bias_voltage: float | None
) -> dict:
    # 1. Input validation

    # 1.1 Samples and model full scale
    check_signal(samples, "Samples", "real", require_finite=True)
    check_number("Full scale", full_scale, "positive")

    # 1.2 Output type and the parameters it needs
    if output_type not in OUTPUT_TYPES:
        raise ValueError(f"Output type must be one of {OUTPUT_TYPES}.")
    if output_type == "voltage":
        if full_scale_voltage is None or voltage_midscale is None:
            raise ValueError("Voltage DAC needs full-scale voltage and mid-scale voltage.")
        if any(v is not None for v in (current_mode, full_scale_current, transimpedance, iv_bias_voltage)):
            raise ValueError("Voltage DAC takes no current mode, current or I/V values (use None).")
        check_number("Full-scale voltage", full_scale_voltage, "positive")
        check_number("Mid-scale voltage", voltage_midscale, "any")
    else:
        if current_mode not in CURRENT_MODES:
            raise ValueError(f"Current mode must be one of {CURRENT_MODES}.")
        if full_scale_current is None:
            raise ValueError("Current DAC needs the full-scale current.")
        if full_scale_voltage is not None or voltage_midscale is not None:
            raise ValueError("Current DAC takes no full-scale or mid-scale voltage (use None).")
        check_number("Full-scale current", full_scale_current, "positive")
        if (transimpedance is None) != (iv_bias_voltage is None):
            raise ValueError("Transimpedance and I/V bias voltage are set together (both or None).")
        if transimpedance is not None:
            check_number("Transimpedance", transimpedance, "non-zero")
            check_number("I/V bias voltage", iv_bias_voltage, "any")

    # 2. Normalized signal: -1 ... +1 at digital full scale
    x = samples / full_scale

    # 3. Voltage-output DAC
    if output_type == "voltage":
        return {
            "signal": voltage_midscale + x * full_scale_voltage,
            "unit": "V",
            "full_scale": float(full_scale_voltage),
            "dc_level": float(voltage_midscale),
        }

    # 4. Current-output DAC: pin currents
    if current_mode == "bipolar":
        current_a, current_b = x * full_scale_current / 2, None
        current, amplitude, dc = current_a, full_scale_current / 2, 0.0
    else:
        current_a = full_scale_current * (1 + x) / 2
        current_b = full_scale_current * (1 - x) / 2
        if current_mode == "unipolar":
            current_b = None
            current, amplitude, dc = current_a, full_scale_current / 2, full_scale_current / 2
        else:
            current, amplitude, dc = current_a - current_b, full_scale_current, 0.0

    result = {"current_a": current_a, "current_b": current_b}
    if transimpedance is None:
        return {"signal": current, "unit": "A", "full_scale": float(amplitude),
                "dc_level": float(dc), **result}

    # 5. I/V conversion (resistor or transimpedance amplifier)
    return {
        "signal": transimpedance * current + iv_bias_voltage,
        "unit": "V",
        "full_scale": float(abs(transimpedance) * amplitude),
        "dc_level": float(transimpedance * dc + iv_bias_voltage),
        **result,
    }
