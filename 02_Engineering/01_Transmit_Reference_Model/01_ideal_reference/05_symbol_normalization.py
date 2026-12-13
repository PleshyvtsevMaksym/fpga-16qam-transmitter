"""2.6 Symbol normalization: unit average squared magnitude of the constellation."""

import numpy as np


# Divide the constellation by sqrt(E_const) so that E{|z_k|^2} = 1
# Source: [BOOK] Proakis eq. (3.2-39), (3.2-42)
def symbol_normalization(points: np.ndarray, qam_order: int) -> np.ndarray:
    # 1. Input validation
    if points is None:
        raise ValueError("Input points cannot be None.")

    points = np.asarray(points)

    if points.size == 0:
        raise ValueError("Input points cannot be empty.")

    if type(qam_order) is not int or qam_order < 4:
        raise ValueError("QAM order must be an integer >= 4.")

    # 2. Average squared magnitude of square M-QAM without the pulse energy, eq. (2.16): 10 for 16-QAM (2.17)
    e_const = 2 * (qam_order - 1) / 3

    # 3. z_k = (i_k + j q_k) / sqrt(E_const), eq. (2.18)
    return points / np.sqrt(e_const)
