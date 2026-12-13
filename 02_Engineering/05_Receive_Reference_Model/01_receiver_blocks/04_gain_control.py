"""R4 Gain control: AGC so that timing and carrier loops see the same amplitude for every input source."""

import numpy as np
from gnuradio import analog

from rx_params import AGC_RATE, AGC_REFERENCE, DDC_FILTER_GAIN


# AGC2 block; start gain from the waveform RMS so that the loop does not start far away
# Source: [GR] gnuradio.analog.agc2_cc
def gain_control(waveform: np.ndarray):
    # 1. Start value: complex baseband RMS = DDC gain * IF RMS / sqrt(2) (Proakis eq. 2.1-12)
    rms = np.sqrt(np.mean(np.square(waveform, dtype=float)))
    if rms == 0:
        raise ValueError("Waveform is all zeros.")
    start_gain = AGC_REFERENCE / (DDC_FILTER_GAIN * rms / np.sqrt(2))

    # 2. AGC2: same attack and decay rate
    return analog.agc2_cc(AGC_RATE, AGC_RATE, AGC_REFERENCE, start_gain)
