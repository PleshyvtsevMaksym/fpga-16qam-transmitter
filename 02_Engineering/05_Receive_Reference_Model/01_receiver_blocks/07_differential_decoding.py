"""R7 Differential decoding of EN 300 429: the two MSBs from the quadrant change, the two LSBs unchanged."""

from gnuradio import gr, blocks, digital

# Quadrant number of the MSBs Ik Qk in +90 degree steps (EN 300 429 Table 1): 00 -> 0, 10 -> 1, 11 -> 2, 01 -> 3
QUADRANT_OF_MSBS = {0b00: 0, 0b10: 1, 0b11: 2, 0b01: 3}

# Quadrant change -> data bits Ak Bk (inverse of Table 1)
MSBS_OF_ROTATION = [0b00, 0b10, 0b11, 0b01]


# Hierarchical block: symbol number Ik Qk b1 b0 in, 2-bit pairs Ak Bk, b1 b0, Ak Bk, ... out
# Why not one Differential Decoder: GNU Radio diff_decoder_bb works mod M on the whole symbol,
# EN 300 429 codes only the quadrant (mod 4) and leaves b1 b0 alone, so the symbol is split first.
# Source: [STD] EN 300 429 cl. 8, Fig. 5, Table 1 | [GR] digital.map_bb, digital.diff_decoder_bb, blocks.interleave
class DifferentialDecoding(gr.hier_block2):

    # Connect: symbol -> quadrant -> diff. decoder mod 4 -> Ak Bk, and symbol -> b1 b0; interleave both
    def __init__(self):
        gr.hier_block2.__init__(
            self, "en300429_differential_decoding",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_char))

        # 1. Lookup tables for all 16 symbol numbers
        to_quadrant = []
        to_lsbs = []
        for symbol in range(16):
            to_quadrant.append(QUADRANT_OF_MSBS[symbol >> 2])
            to_lsbs.append(symbol & 0b11)

        # 2. MSB path: quadrant, (q_k - q_k-1) mod 4, rotation -> Ak Bk (start quadrant 0, as in the transmitter)
        self.quadrant = digital.map_bb(to_quadrant)
        self.decoder = digital.diff_decoder_bb(4)
        self.msbs = digital.map_bb(MSBS_OF_ROTATION)

        # 3. LSB path: b1 b0 pass unchanged
        self.lsbs = digital.map_bb(to_lsbs)

        # 4. Ak Bk first, then b1 b0 (MSBs first as in the byte-to-symbol conversion)
        self.interleave = blocks.interleave(gr.sizeof_char, 1)

        self.connect(self, self.quadrant, self.decoder, self.msbs, (self.interleave, 0))
        self.connect(self, self.lsbs, (self.interleave, 1))
        self.connect(self.interleave, self)
