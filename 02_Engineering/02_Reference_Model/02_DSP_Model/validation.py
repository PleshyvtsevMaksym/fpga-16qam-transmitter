"""
Shared input checks used by the model functions.

Only generic, repeated checks live here (is it an array, a finite number, a
positive integer). Checks that belong to the logic of one function (units,
parameter combinations, filter types) stay in that function.
"""

import numbers

import numpy as np

SIGNAL_KINDS = ("real", "complex", "numeric")
NUMBER_RANGES = ("positive", "non-negative", "non-zero", "any")


# Source: [DESIGN] shared input check (own)
def check_signal(samples, name: str, kind: str, require_finite: bool) -> None:
    """
    Check a signal: non-empty 1D NumPy array of the right kind.

    Raises TypeError for a non-array, non-numeric or wrong-kind array
    (complex where real is needed, real where complex is needed), and
    ValueError for a wrong shape, an empty array or NaN / inf values.

    Parameters
    ----------
    samples : any
        Value to check.
    name : str
        Name used in the error message, e.g. "Samples".
    kind : str
        "real", "complex" or "numeric" (real or complex).
    require_finite : bool
        True: NaN and inf are refused.
    """
    if not isinstance(samples, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array.")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.issubdtype(samples.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values.")
    if kind == "real" and np.iscomplexobj(samples):
        raise TypeError(f"{name} must contain real values.")
    if kind == "complex" and not np.issubdtype(samples.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain complex values.")
    if require_finite and not np.all(np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values.")


# Source: [DESIGN] shared input check (own)
def check_number(name: str, value, allowed: str) -> None:
    """
    Check a scalar: a real finite number in the allowed range.

    Raises TypeError for a non-number (bool and str included) and ValueError
    for NaN / inf or a value outside "positive", "non-negative", "non-zero"
    (any sign, e.g. an inverting gain) or "any".
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number.")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if allowed == "positive" and value <= 0:
        raise ValueError(f"{name} must be positive.")
    if allowed == "non-negative" and value < 0:
        raise ValueError(f"{name} must be non-negative.")
    if allowed == "non-zero" and value == 0:
        raise ValueError(f"{name} must be non-zero.")


# Source: [DESIGN] shared input check (own)
def check_optional_number(name: str, value, allowed: str) -> None:
    """Same as check_number, but None (= switched off) is accepted."""
    if value is not None:
        check_number(name, value, allowed)


# Source: [DESIGN] shared input check (own)
def check_integer(name: str, value, minimum: int) -> None:
    """Check an integer >= minimum (bool refused); raises ValueError."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


# Source: [DESIGN] shared input check (own)
def check_below_nyquist(name: str, frequency, sampling_rate) -> None:
    """Check 0 < frequency < sampling_rate / 2; raises ValueError."""
    if not np.isfinite(frequency) or not 0 < frequency < sampling_rate / 2:
        raise ValueError(f"{name} must be between 0 and the Nyquist frequency.")
