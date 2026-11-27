"""03-08 DAC analog output: model signal -> physical volts or amperes at the DAC pins."""

import numpy as np

OUTPUT_TYPES = ("voltage", "current")
CURRENT_MODES = ("bipolar", "unipolar", "differential")


def _check_number(name, value, allow_zero, allow_negative):
    """Raise if value is not a finite real number with the allowed sign."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be numeric.")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if (value < 0 and not allow_negative) or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}.")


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
    """
    Convert the DAC output from model units to the real signal at the DAC pins.

    Scale so that digital full scale is +-1:
        x = samples / full_scale
    A voltage DAC outputs a voltage around its mid-scale level:
        v = V_mid + x * V_FS
    A current DAC steers I_FS between two pins; the board uses them as:
        bipolar       i = x * I_FS / 2
        unipolar      i = I_FS * (1 + x) / 2     one pin, DC = I_FS / 2
        differential  i = IOUTA - IOUTB = x * I_FS   DC cancels
    The filter needs a voltage, so a resistor or TIA converts the current
    (R_T < 0 = inverting TIA, V_bias = added DC):
        v = R_T * i + V_bias

    Parameters
    ----------
    samples : np.ndarray
        DAC output in model units on the analog grid (03-01 ... 03-07).
    full_scale : float
        Model value of digital full scale (peak), same units as samples.
    output_type : str
        "voltage" or "current".
    full_scale_voltage : float or None
        Voltage DAC: output peak at digital full scale, V. Else None.
    voltage_midscale : float or None
        Voltage DAC: output at mid-scale code (DC bias), V; 0 = bipolar. Else None.
    current_mode : str or None
        Current DAC: "bipolar", "unipolar" or "differential". Else None.
    full_scale_current : float or None
        Current DAC: full-scale current I_FS of one output, A. Else None.
    transimpedance : float or None
        Current DAC: I/V gain in V/A (ohm); None = output stays a current.
    iv_bias_voltage : float or None
        DC voltage added by the I/V stage (reference / common mode), V; None with no I/V.

    Returns
    -------
    dict
        "signal" (V or A), "unit" ("V" or "A"), "full_scale" (peak of the AC part at
        digital full scale, in unit), "dc_level" (in unit); current DACs also
        "current_a", "current_b" (pin currents, A; current_b is None unless differential).
    """

    # 1. Input validation

    # 1.1 Samples and model full scale
    if not isinstance(samples, np.ndarray):
        raise TypeError("Samples must be a NumPy array.")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Samples must be a non-empty 1D array.")
    if not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples):
        raise TypeError("Samples must contain real numeric values.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Samples must be finite.")
    _check_number("Full scale", full_scale, allow_zero=False, allow_negative=False)

    # 1.2 Output type and the parameters it needs
    if output_type not in OUTPUT_TYPES:
        raise ValueError(f"Output type must be one of {OUTPUT_TYPES}.")
    if output_type == "voltage":
        if full_scale_voltage is None or voltage_midscale is None:
            raise ValueError("Voltage DAC needs full-scale voltage and mid-scale voltage.")
        if any(v is not None for v in (current_mode, full_scale_current, transimpedance, iv_bias_voltage)):
            raise ValueError("Voltage DAC takes no current mode, current or I/V values (use None).")
        _check_number("Full-scale voltage", full_scale_voltage, allow_zero=False, allow_negative=False)
        _check_number("Mid-scale voltage", voltage_midscale, allow_zero=True, allow_negative=True)
    else:
        if current_mode not in CURRENT_MODES:
            raise ValueError(f"Current mode must be one of {CURRENT_MODES}.")
        if full_scale_current is None:
            raise ValueError("Current DAC needs the full-scale current.")
        if full_scale_voltage is not None or voltage_midscale is not None:
            raise ValueError("Current DAC takes no full-scale or mid-scale voltage (use None).")
        _check_number("Full-scale current", full_scale_current, allow_zero=False, allow_negative=False)
        if (transimpedance is None) != (iv_bias_voltage is None):
            raise ValueError("Transimpedance and I/V bias voltage are set together (both or None).")
        if transimpedance is not None:
            _check_number("Transimpedance", transimpedance, allow_zero=False, allow_negative=True)
            _check_number("I/V bias voltage", iv_bias_voltage, allow_zero=True, allow_negative=True)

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
