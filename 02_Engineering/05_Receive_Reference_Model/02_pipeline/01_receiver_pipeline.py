"""01 Receiver pipeline, in the order of the receiver steps R1-R9:
waveform -> DDC -> matched filter -> AGC -> symbol sync -> carrier recovery + demapping
-> differential decoding -> bits -> frame synchronization.
Input: real IF waveform and its sampling frequency only (no knowledge of the source, no transmitted bits).
No metrics (MER, EVM, BER, PSD) are calculated here: that is the job of 04_Measurement_Setup."""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from gnuradio import gr, blocks

# Signal parameters and the EN 300 429 mapping come from the transmitter model (single source of truth)
RECEIVER_MODEL = Path(__file__).resolve().parents[1]
TRANSMIT_MODEL = RECEIVER_MODEL.parent / "01_Transmit_Reference_Model"
for folder in (RECEIVER_MODEL, TRANSMIT_MODEL):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from params import SYMBOL_RATE  # noqa: E402

_rx = import_module("01_receiver_blocks")
waveform_source = _rx.waveform_source
digital_down_conversion = _rx.digital_down_conversion
matched_filter = _rx.matched_filter
gain_control = _rx.gain_control
symbol_synchronization = _rx.symbol_synchronization
en300429_constellation = _rx.en300429_constellation
carrier_recovery_demapping = _rx.carrier_recovery_demapping
DifferentialDecoding = _rx.DifferentialDecoding
bit_recovery = _rx.bit_recovery
sync_byte_correlators = _rx.sync_byte_correlators
frame_synchronization = _rx.frame_synchronization


# Run the GNU Radio receiver on one recorded IF waveform and return all intermediate results
def run_receiver_pipeline(waveform: np.ndarray, sample_rate: float) -> dict:
    waveform = np.asarray(waveform, dtype=float)
    flowgraph = gr.top_block()

    # R1 Waveform input
    source = waveform_source(waveform)

    # R2 Digital down-conversion to complex baseband
    ddc, baseband_rate = digital_down_conversion(sample_rate)

    # R3 Matched RRC filter
    rrc = matched_filter(baseband_rate)

    # R4 Gain control
    agc = gain_control(waveform)

    # R5 Symbol synchronization (uses the EN 300 429 constellation for its decisions)
    constellation = en300429_constellation()
    timing = symbol_synchronization(baseband_rate, constellation)

    # R6 Carrier recovery and demapping to symbol numbers Ik Qk b1 b0
    receiver = carrier_recovery_demapping(constellation)

    # R7 Differential decoding of the two MSBs
    differential = DifferentialDecoding()

    # R8 Bits, MSB first
    repack = bit_recovery()

    # R9 Sync byte correlators (tags only, bits pass unchanged)
    packet_correlator, group_correlator = sync_byte_correlators()

    # Sinks for every output of the receiver
    baseband_sink = blocks.vector_sink_c()
    timing_sink = blocks.vector_sink_c()
    symbols_sink = blocks.vector_sink_c()
    decisions_sink = blocks.vector_sink_b()
    phase_sink = blocks.vector_sink_f()
    frequency_sink = blocks.vector_sink_f()
    bits_sink = blocks.vector_sink_b()
    phase_error_sink = blocks.vector_sink_f()

    flowgraph.connect(source, ddc, rrc, agc, timing, receiver)
    flowgraph.connect(agc, baseband_sink)
    flowgraph.connect(timing, timing_sink)
    flowgraph.connect((receiver, 0), differential, repack, packet_correlator, group_correlator, bits_sink)
    flowgraph.connect((receiver, 0), decisions_sink)
    flowgraph.connect((receiver, 1), phase_error_sink)
    flowgraph.connect((receiver, 2), phase_sink)
    flowgraph.connect((receiver, 3), frequency_sink)
    flowgraph.connect((receiver, 4), symbols_sink)
    flowgraph.run()

    # R9 Frame synchronization on the tag positions
    bits = np.array(bits_sink.data(), dtype=np.uint8)
    sync_offsets = []
    for tag in bits_sink.tags():
        sync_offsets.append(tag.offset)
    frames = frame_synchronization(bits, sync_offsets)

    return {
        "sample_rate": float(sample_rate),
        "baseband": np.array(baseband_sink.data()),
        "baseband_rate": baseband_rate,
        "symbols_after_timing": np.array(timing_sink.data()),
        "symbols": np.array(symbols_sink.data()),
        "symbol_rate": float(SYMBOL_RATE),
        "symbol_decisions": np.array(decisions_sink.data(), dtype=np.uint8),
        "constellation_points": np.array(constellation.points()),
        "carrier_phase": np.array(phase_sink.data()),
        "carrier_frequency": np.array(frequency_sink.data()),
        "carrier_phase_error": np.array(phase_error_sink.data()),
        "bits": bits,
        "packets": frames["packets"],
        "packet_start_bits": frames["packet_start_bits"],
        "packet_sync_ok": frames["packet_sync_ok"],
        "group_start_bits": frames["group_start_bits"],
        "locked": frames["locked"],
        "lock_bit": frames["lock_bit"],
    }
