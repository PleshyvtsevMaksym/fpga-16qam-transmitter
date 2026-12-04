"""06-01 Decoder (receiver side, built at the end): EN 300 429 demapping and differential decoding."""

import sys
from importlib import import_module
from pathlib import Path

# The receiver uses the transmitter's Fig. 7 table
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_Transmit_Reference_Model"))
EN300429_TABLE = import_module("01_ideal_reference").EN300429_TABLE
REVERSE_EN300429_TABLE = {point: label for label, point in EN300429_TABLE.items()}

# Quadrant index of the two MSBs (Ik, Qk) in +pi/2 steps (EN 300 429 Table 1)
_QUADRANT = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
_ROTATION_BITS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}


# Ideal integer I/Q levels -> bits Ik Qk b1 b0 (exact lookup, round noisy samples first)
def qam16_en300429_demapping(i_symbols, q_symbols):

    # 1. Input validation
    if i_symbols is None or q_symbols is None:
        raise ValueError("I and Q symbols cannot be None.")
    if len(i_symbols) != len(q_symbols):
        raise ValueError("I and Q symbols must have the same length.")
    if not all((i, q) in REVERSE_EN300429_TABLE for i, q in zip(i_symbols, q_symbols)):
        raise ValueError("Invalid I/Q amplitude detected.")

    # 2. Look up the 4 bits of every point
    recovered_bits = []
    for i, q in zip(i_symbols, q_symbols):
        recovered_bits.extend(REVERSE_EN300429_TABLE[(i, q)])

    return recovered_bits


# Undo cl. 8: rotation between consecutive quadrants gives the original MSBs back
def differential_decode(bits):

    # 1. Input validation
    if bits is None or len(bits) % 4 != 0 or not all(bit in (0, 1) for bit in bits):
        raise ValueError("Bits must be 0/1, 4 per symbol.")

    # 2. rotation = (quadrant_k - quadrant_k-1) mod 4, start from quadrant 0
    decoded = []
    previous = 0
    for index in range(0, len(bits), 4):
        i_k, q_k, b1, b0 = bits[index:index + 4]
        quadrant = _QUADRANT[(i_k, q_k)]
        decoded.extend((*_ROTATION_BITS[(quadrant - previous) % 4], b1, b0))
        previous = quadrant

    return decoded
