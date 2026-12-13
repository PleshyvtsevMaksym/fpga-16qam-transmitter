"""03-03 Clock jitter: white random jitter of the DAC update instants."""

import numpy as np

from validation import check_number, check_signal


# Add the error caused by white random jitter of the DAC clock
def add_clock_jitter(
    samples: np.ndarray,
    jitter_rms: float | None,
    sampling_rate: float,
    seed: int | None
) -> np.ndarray:
    # 1. Input validation
    check_signal(samples, "Samples", "real", require_finite=False)

    # 2. Ideal clock
    if jitter_rms is None:
        return samples.copy()

    check_number("Jitter", jitter_rms, "non-negative")
    check_number("Sampling rate", sampling_rate, "positive")

    # 3. Random timing error of every clock edge
    rng = np.random.default_rng(seed)
    time_errors = rng.normal(loc=0.0, scale=jitter_rms, size=samples.size)

    # 4. Size of every DAC step (output starts from mid-scale, 0)
    steps = np.diff(samples, prepend=0.0)

    # 5. Amplitude error of a late or early step
    amplitude_errors = -steps * time_errors * sampling_rate

    return samples + amplitude_errors
