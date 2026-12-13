"""R2 Digital down-conversion: real IF -> complex baseband, low-pass filter and decimation in one GNU Radio block."""

from gnuradio import filter
from gnuradio.filter import firdes

from params import SYMBOL_RATE, IF_FREQUENCY, BASEBAND_BANDWIDTH
from rx_params import RX_MIN_SAMPLES_PER_SYMBOL, DDC_FILTER_GAIN


# Mix the IF to 0 Hz, low-pass and decimate; returns the block and the new sampling frequency
# Source: [GR] gnuradio.filter.freq_xlating_fir_filter_fcf, firdes.low_pass | [BOOK] Lyons Sec. 8.4 (digital downconversion)
def digital_down_conversion(sample_rate: float):
    # 1. Input validation: IF with its band must lie in the first Nyquist zone of the input
    if not (IF_FREQUENCY + BASEBAND_BANDWIDTH < sample_rate / 2):
        raise ValueError("Sampling frequency too low for the IF signal.")

    # 2. Largest integer decimation that keeps >= RX_MIN_SAMPLES_PER_SYMBOL samples per symbol
    decimation = int(sample_rate // (RX_MIN_SAMPLES_PER_SYMBOL * SYMBOL_RATE))
    if decimation < 1:
        raise ValueError("Sampling frequency below the minimum samples per symbol.")
    output_rate = sample_rate / decimation

    # 3. Low-pass: passes B_BB, cutoff 2 B_BB, transition width B_BB (stopband ends below output_rate - B_BB, no aliasing)
    taps = firdes.low_pass(DDC_FILTER_GAIN, sample_rate, 2 * BASEBAND_BANDWIDTH, BASEBAND_BANDWIDTH)

    # 4. Frequency Xlating FIR Filter: x[n] e^(-j 2 pi f_IF n / Fs) -> FIR -> keep every D-th sample
    block = filter.freq_xlating_fir_filter_fcf(decimation, taps, IF_FREQUENCY, sample_rate)
    return block, output_rate
