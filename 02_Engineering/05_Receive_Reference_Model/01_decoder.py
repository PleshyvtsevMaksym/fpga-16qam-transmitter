"""05-01 Decoder (receiver side, built at the end): EN 300 429 demapping and differential decoding."""

import sys
from importlib import import_module
from pathlib import Path

# The receiver uses the same Fig. 7 table as the transmitter
TRANSMIT_MODEL = Path(__file__).resolve().parents[1] / "01_Transmit_Reference_Model"
sys.path.insert(0, str(TRANSMIT_MODEL))
EN300429_TABLE = import_module("01_ideal_reference").EN300429_TABLE

# Reverse table: integer point (I, Q) -> symbol bits (Ik, Qk, b1, b0)
REVERSE_EN300429_TABLE = {}
for bits, point in EN300429_TABLE.items():
    REVERSE_EN300429_TABLE[point] = bits

# Quadrant number of the two MSBs (Ik, Qk), counted in +90 degree steps (EN 300 429 Table 1)
QUADRANT = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
ROTATION_BITS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}


# Ideal integer I/Q levels -> bits Ik Qk b1 b0 (exact lookup, round noisy samples first)
def qam16_en300429_demapping(i_symbols, q_symbols):

    # 1. Input validation
    if i_symbols is None or q_symbols is None:
        raise ValueError("I and Q symbols cannot be None.")
    if len(i_symbols) != len(q_symbols):
        raise ValueError("I and Q symbols must have the same length.")

    # 2. Look up the 4 bits of every point
    recovered_bits = []
    for i, q in zip(i_symbols, q_symbols):
        if (i, q) not in REVERSE_EN300429_TABLE:
            raise ValueError("Invalid I/Q amplitude detected.")
        recovered_bits.extend(REVERSE_EN300429_TABLE[(i, q)])

    return recovered_bits


# Undo cl. 8: the rotation between two neighbouring quadrants gives the original MSBs back
def differential_decode(bits):

    # 1. Input validation
    if bits is None or len(bits) % 4 != 0:
        raise ValueError("Bits must come in whole 4-bit symbols.")

    # 2. rotation = (quadrant_k - quadrant_k-1) mod 4, start from quadrant 0
    decoded = []
    previous_quadrant = 0
    for index in range(0, len(bits), 4):
        i_k, q_k, b1, b0 = bits[index:index + 4]
        quadrant = QUADRANT[(i_k, q_k)]
        rotation = (quadrant - previous_quadrant) % 4
        a_k, b_k = ROTATION_BITS[rotation]
        decoded.extend([a_k, b_k, b1, b0])
        previous_quadrant = quadrant

    return decoded
