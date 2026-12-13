"""R5 Symbol synchronization: timing recovery, one output sample per symbol."""

from gnuradio import digital

from params import SYMBOL_RATE
from rx_params import TIMING_LOOP_BANDWIDTH, TIMING_DAMPING, TIMING_MAX_DEVIATION


# Symbol Sync with the modified Mueller and Muller detector; it decides with the EN 300 429 constellation
# Source: [GR] gnuradio.digital.symbol_sync_cc, TED_MOD_MUELLER_AND_MULLER | Mueller, Muller, IEEE Trans. Commun. 1976
def symbol_synchronization(baseband_rate: float, constellation):
    # 1. Nominal samples per symbol (may be fractional, the MMSE interpolator handles it)
    samples_per_symbol = baseband_rate / SYMBOL_RATE

    # 2. Timing loop, 1 output sample per symbol
    return digital.symbol_sync_cc(
        digital.TED_MOD_MUELLER_AND_MULLER,
        samples_per_symbol,
        TIMING_LOOP_BANDWIDTH,
        TIMING_DAMPING,
        1.0,
        TIMING_MAX_DEVIATION,
        1,
        constellation,
        digital.IR_MMSE_8TAP,
    )
