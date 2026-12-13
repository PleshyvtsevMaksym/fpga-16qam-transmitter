"""R8 Bit recovery: 2-bit pairs -> one bit per byte, MSB first."""

from gnuradio import gr, blocks


# Repack Bits: 2 bits per input byte -> 1 bit per output byte, MSB first (same order as the transmitter)
# Source: [GR] gnuradio.blocks.repack_bits_bb | [STD] EN 300 429 cl. 8, Fig. 5 (MSB first)
def bit_recovery():
    return blocks.repack_bits_bb(2, 1, "", False, gr.GR_MSB_FIRST)
