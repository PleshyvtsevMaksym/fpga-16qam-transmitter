"""2.7 Zero-insertion upsampling: each symbol followed by L - 1 zeros."""

import numpy as np


# Insert L - 1 zeros after every symbol
# Source: [BOOK] Lyons Sec. 10.4, Fig. 10-7
def zero_insertion_upsampling(symbols: np.ndarray, samples_per_symbol: int) -> np.ndarray:
    # 1. Input validation
    if symbols is None:
        raise ValueError("Input symbols cannot be None.")

    symbols = np.asarray(symbols)

    if symbols.size == 0:
        raise ValueError("Input symbols cannot be empty.")

    if type(samples_per_symbol) is not int or samples_per_symbol <= 0:
        raise ValueError("Samples per symbol L must be a positive integer.")

    # 2. Output of L samples per symbol, all zero
    upsampled = np.zeros(len(symbols) * samples_per_symbol, dtype=complex)

    # 3. x[n] = z_k for n = k L, eq. (2.22)
    for k in range(len(symbols)):
        upsampled[k * samples_per_symbol] = symbols[k]

    return upsampled
