"""04-02 Output stage: buffer / amplifier gain, rail clipping, output and load impedance."""

import numpy as np

from validation import check_number, check_optional_number, check_signal


# Source: [DESIGN] op-amp stage (off on the passive board) | Req: DSP-014, OUT-007
def apply_output_stage(
    samples: np.ndarray,
    unit: str,
    buffer_enabled: bool,
    voltage_gain: float | None,
    voltage_min: float | None,
    voltage_max: float | None,
    output_impedance: float,
    load_impedance: float | None
) -> dict:
    """
    Drive the load: optional buffer or amplifier, rail clipping, output divider.

    The amplifier multiplies by G but cannot pass its rails:
        v_src = clip(G * v_in, V_min, V_max)
    Output and load resistance form a divider (50 into 50 ohm = half, -6 dB):
        v_load = v_src * R_L / (R_L + R_out)
    Bandwidth is in 04-01 and noise in 04-03, so nothing is counted twice.

    Parameters
    ----------
    samples : np.ndarray
        Filter output voltage (04-01), V.
    unit : str
        Unit of samples; must be "V".
    buffer_enabled : bool
        True: unity-gain buffer between filter and load (isolates the filter).
    voltage_gain : float or None
        Op-amp voltage gain G (V/V, negative = inverting); None = no amplifier.
    voltage_min : float or None
        Lower output swing of the active stage, V; None = no clipping.
    voltage_max : float or None
        Upper output swing of the active stage, V; None = no clipping.
    output_impedance : float
        Source resistance seen by the load, ohm (e.g. 50 back-termination; 0 = ideal).
    load_impedance : float or None
        Load resistance, ohm (50 = spectrum analyzer / VSA input); None = open (high-Z).

    Returns
    -------
    dict
        "source" (v_src, V), "output" (v_load, V), "gain" (G * divider, V/V),
        "divider" (R_L / (R_L + R_out)), "clipped_samples" (int), "load_current"
        (A, None for an open load).
    """

    # 1. Input validation

    # 1.1 Samples and unit
    check_signal(samples, "Samples", "real", require_finite=True)
    if unit != "V":
        raise ValueError('Output stage input must be a voltage (unit "V").')

    # 1.2 Active stage
    if not isinstance(buffer_enabled, (bool, np.bool_)):
        raise TypeError("Buffer enabled must be True or False.")
    check_optional_number("Voltage gain", voltage_gain, "non-zero")
    active = bool(buffer_enabled) or voltage_gain is not None
    if (voltage_min is None) != (voltage_max is None):
        raise ValueError("Voltage limits are set together (both or None).")
    if voltage_min is not None:
        if not active:
            raise ValueError("Voltage limits need an active stage (buffer or gain).")
        check_number("Voltage min", voltage_min, "any")
        check_number("Voltage max", voltage_max, "any")
        if voltage_min >= voltage_max:
            raise ValueError("Voltage min must be below voltage max.")

    # 1.3 Impedances
    check_number("Output impedance", output_impedance, "non-negative")
    check_optional_number("Load impedance", load_impedance, "positive")

    # 2. Active stage: gain and clipping at the output swing
    gain = 1.0 if voltage_gain is None else float(voltage_gain)
    source = gain * samples
    clipped = 0
    if voltage_min is not None:
        clipped = int(np.count_nonzero((source < voltage_min) | (source > voltage_max)))
        source = np.clip(source, voltage_min, voltage_max)

    # 3. Output impedance and load: resistive divider
    divider = 1.0 if load_impedance is None else load_impedance / (load_impedance + output_impedance)
    output = divider * source

    return {
        "source": source,
        "output": output,
        "gain": gain * divider,
        "divider": divider,
        "clipped_samples": clipped,
        "load_current": None if load_impedance is None else output / load_impedance,
    }
