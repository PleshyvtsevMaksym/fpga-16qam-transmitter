"""01-03 Symbol normalization: scale the symbols to unit average energy."""

import numpy as np

from validation import check_number


# Scale QAM symbols to unit average energy
def normalize_symbols(symbols: np.ndarray, average_energy: float) -> np.ndarray:
    # 1. Input validation
    if symbols is None:
        raise ValueError("Input symbols cannot be None.")

    symbols = np.asarray(symbols)

    if symbols.size == 0:
        raise ValueError("Input symbols cannot be empty.")

    check_number("Average energy", average_energy, "positive")

    # 2. Scale amplitudes by 1 / sqrt(Es)
    return symbols / np.sqrt(average_energy)
