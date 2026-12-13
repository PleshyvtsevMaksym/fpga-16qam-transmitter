"""R3 Matched filtering: Root Raised Cosine filter matched to the transmitter pulse."""

from gnuradio import filter
from gnuradio.filter import firdes

from params import SYMBOL_RATE, RRC_ROLLOFF, RRC_SPAN


# RRC FIR with the transmitter roll-off and span at the baseband sampling frequency
# Source: [GR] gnuradio.filter.firdes.root_raised_cosine, fir_filter_ccf | [BOOK] Proakis Sec. 9.2 (matched filter for RRC)
def matched_filter(baseband_rate: float):
    # 1. Same span in symbols as the transmitter, odd tap count for a centre tap
    num_taps = int(RRC_SPAN * baseband_rate / SYMBOL_RATE) | 1

    # 2. RRC taps, gain 1 (amplitude is set by the AGC afterwards)
    taps = firdes.root_raised_cosine(1.0, baseband_rate, SYMBOL_RATE, RRC_ROLLOFF, num_taps)
    return filter.fir_filter_ccf(1, taps)
