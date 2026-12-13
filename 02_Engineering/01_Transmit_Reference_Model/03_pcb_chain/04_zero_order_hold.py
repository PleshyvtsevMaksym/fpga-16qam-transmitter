"""03-04 Zero-order hold: the DAC holds every sample for one clock period."""

import numpy as np

from validation import check_integer, check_signal


# Hold every DAC sample for one clock period on an M times finer analog grid
def apply_zero_order_hold(
    samples: np.ndarray,
    oversampling: int
) -> np.ndarray:
    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)
    check_integer("Oversampling", oversampling, 1)

    # 2. Bypass: no analog grid
    if oversampling == 1:
        return samples.copy()

    # 3. Repeat every DAC sample M times
    return np.repeat(samples, int(oversampling))
