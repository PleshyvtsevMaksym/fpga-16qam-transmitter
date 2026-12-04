"""02-01 Fixed-point arithmetic: bit-true integer operations of the FPGA."""

import numbers

import numpy as np


ROUNDING_MODES = ("round", "truncate")


# Return the two's complement range of a signed N-bit word
def signed_range(num_bits: int) -> tuple[int, int]:
    if not isinstance(num_bits, numbers.Integral) or num_bits < 2:
        raise ValueError("Word width must be an integer >= 2.")

    return -(2 ** (num_bits - 1)), 2 ** (num_bits - 1) - 1


# Smallest signed word width that holds every value in [-max_abs, max_abs]
def required_bits(max_abs: int) -> int:
    if max_abs < 0:
        raise ValueError("Maximum absolute value must be non-negative.")

    return int(max_abs).bit_length() + 1


# Convert real filter coefficients to signed N-bit integers, like a Vivado .coe file
def quantize_coefficients(
    coefficients: np.ndarray,
    num_bits: int
) -> tuple[np.ndarray, float]:
    # 1. Input validation
    coefficients = np.asarray(coefficients)

    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("Coefficients must be a non-empty 1D array.")

    if np.iscomplexobj(coefficients) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Coefficients must be real and finite.")

    _, max_code = signed_range(num_bits)
    peak = np.max(np.abs(coefficients))

    if peak == 0:
        raise ValueError("Coefficients must not be all zero.")

    # 2. Scale the largest coefficient to the largest code
    scale = max_code / peak

    # 3. Round to integers
    return np.round(coefficients * scale).astype(np.int64), float(scale)


# Divide integers by 2^shift as the FPGA does: drop the lowest bits
def shift_right(values: np.ndarray, shift: int, rounding: str) -> np.ndarray:
    # 1. Input validation
    values = np.asarray(values)

    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("Values must be integers.")

    if not isinstance(shift, numbers.Integral) or shift < 0:
        raise ValueError("Shift must be a non-negative integer.")

    if rounding not in ROUNDING_MODES:
        raise ValueError(f"Rounding must be one of {ROUNDING_MODES}.")

    values = values.astype(np.int64)

    # 2. Nothing to drop
    if shift == 0:
        return values.copy()

    # 3. Arithmetic shift with the chosen rounding
    if rounding == "round":
        values = values + (1 << (shift - 1))

    return values >> shift


# Limit integers to a signed N-bit word, like saturation logic
def saturate(values: np.ndarray, num_bits: int) -> tuple[np.ndarray, int]:
    min_value, max_value = signed_range(num_bits)
    values = np.asarray(values).astype(np.int64)

    num_clipped = int(np.count_nonzero((values < min_value) | (values > max_value)))

    return np.clip(values, min_value, max_value), num_clipped
